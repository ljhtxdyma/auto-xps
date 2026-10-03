#!/usr/bin/env python3
"""Read-only, fail-closed audit of every commit reachable from a publication ref.

Policy is read from the working tree's publication.toml. This is a guard against
accidental disclosure, not a substitute for reviewing the policy and content.
Only paths and fixed reason labels are printed; Git stderr and matched contents
are deliberately never echoed. No dependencies beyond Python 3.11 and Git.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib


class AuditError(Exception):
    """An audit could not be completed safely."""


@dataclass(frozen=True)
class Policy:
    allowed_paths: tuple[str, ...]
    max_file_bytes: int
    denied_sha256: frozenset[str]


TOKEN_PATTERNS = (
    ("GitHub token marker", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("GitHub fine-grained token marker", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{40,}\b")),
    ("AWS access-key marker", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")),
    ("private-key marker", re.compile(
        r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----")),
)
OBJECT_ID = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})\Z")


def git(repo: Path, *arguments: str) -> bytes:
    """Never run a shell, a network command, or Git replacement objects."""
    try:
        result = subprocess.run(
            ["git", "--no-replace-objects", "-C", str(repo), *arguments],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""},
        )
    except OSError as error:
        raise AuditError("Git is unavailable") from error
    if result.returncode:
        raise AuditError("Git could not inspect the requested repository or revision")
    return result.stdout


def repository_root(directory: Path) -> Path:
    root = Path(git(directory, "rev-parse", "--show-toplevel").decode().strip())
    if git(root, "rev-parse", "--is-shallow-repository").strip() != b"false":
        raise AuditError("shallow repositories cannot prove complete publication history")
    graft_path = Path(git(root, "rev-parse", "--git-path", "info/grafts").decode().strip())
    if not graft_path.is_absolute():
        graft_path = root / graft_path
    if graft_path.exists() and graft_path.stat().st_size:
        raise AuditError("legacy Git grafts can conceal publication history")
    return root


def valid_path(path: str) -> bool:
    if not path or "\\" in path or ":" in path or any(ord(c) < 32 for c in path):
        return False
    return all(part not in ("", ".", "..") for part in path.split("/"))


def validate_pattern(pattern: object) -> str:
    if not isinstance(pattern, str) or not valid_path(pattern):
        raise AuditError("invalid allowed_paths policy")
    if "**" in pattern:
        prefix = pattern.removesuffix("/**")
        if prefix == pattern or any(char in prefix for char in "*?[]"):
            raise AuditError("recursive policy patterns must be a literal directory followed by /**")
    return pattern


def load_policy(repo: Path) -> Policy:
    try:
        raw = tomllib.loads((repo / "publication.toml").read_text(encoding="utf-8"))
        data = raw["publication"]
        paths, limit = data["allowed_paths"], data["max_file_bytes"]
        denied = data.get("denied_sha256", [])
    except (OSError, UnicodeError, tomllib.TOMLDecodeError, KeyError, TypeError) as error:
        raise AuditError("publication.toml is missing or invalid") from error
    if not isinstance(paths, list) or not paths:
        raise AuditError("allowed_paths must be a nonempty list")
    if type(limit) is not int or limit <= 0:
        raise AuditError("max_file_bytes must be a positive integer")
    if not isinstance(denied, list) or any(
        not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None
        for value in denied
    ):
        raise AuditError("denied_sha256 must contain only SHA-256 digests")
    return Policy(tuple(validate_pattern(path) for path in paths), limit,
                  frozenset(value.lower() for value in denied))


def path_allowed(path: str, patterns: tuple[str, ...]) -> bool:
    if not valid_path(path):
        return False
    parts = path.split("/")
    for pattern in patterns:
        if pattern.endswith("/**"):
            if path.startswith(pattern[:-2]):
                return True
            continue
        expected = pattern.split("/")
        if len(parts) == len(expected) and all(
            fnmatch.fnmatchcase(part, rule) for part, rule in zip(parts, expected)
        ):
            return True
    return False


def marker_reasons(text: str) -> tuple[str, ...]:
    return tuple(label for label, pattern in TOKEN_PATTERNS if pattern.search(text))


def inspect_object(repo: Path, oid: str, kind: str, policy: Policy):
    """Return bounded raw object bytes and reasons, never display their content."""
    size = int(git(repo, "cat-file", "-s", oid))
    if size > policy.max_file_bytes:
        return None, ("file or metadata object exceeds max_file_bytes",)
    contents = git(repo, "cat-file", kind, oid)
    reasons = []
    if hashlib.sha256(contents).hexdigest() in policy.denied_sha256:
        reasons.append("content matches denied_sha256")
    # All markers are ASCII: a stray non-UTF-8 byte must not conceal a token.
    text = contents.decode("utf-8-sig", errors="replace")
    reasons.extend(marker_reasons(text))
    return contents, tuple(reasons)


def resolve_revision(repo: Path, revision: str) -> str:
    resolved = git(repo, "rev-parse", "--verify", "--end-of-options",
                   revision).decode("ascii").strip()
    if not OBJECT_ID.fullmatch(resolved):
        raise AuditError("revision did not resolve to one object")
    return resolved


def peel_tags(repo: Path, oid: str, policy: Policy, issues: set[tuple[str, str]],
              checked_tags: dict[str, str | None]) -> str | None:
    """Inspect annotated tags before peeling, including tags pointing at tags."""
    visited: set[str] = set()
    while git(repo, "cat-file", "-t", oid).strip() == b"tag":
        if oid in visited:
            raise AuditError("annotated tag chain is cyclic")
        visited.add(oid)
        if oid not in checked_tags:
            contents, reasons = inspect_object(repo, oid, "tag", policy)
            issues.update(("<tag " + oid + ">", reason) for reason in reasons)
            checked_tags[oid] = tag_target(contents)
        oid = checked_tags[oid]
        if oid is None:
            return None  # Oversized metadata already makes the audit fail.
    if git(repo, "cat-file", "-t", oid).strip() != b"commit":
        raise AuditError("publication revision must ultimately reference a commit")
    return oid


def tag_target(contents: bytes | None) -> str | None:
    if contents is None:
        return None
    header = contents.split(b"\n", 1)[0].decode("ascii")
    prefix, separator, oid = header.partition(" ")
    if prefix != "object" or not separator or not OBJECT_ID.fullmatch(oid):
        raise AuditError("invalid annotated tag target")
    return oid


def tree_entries(repo: Path, tree: str):
    for entry in git(repo, "ls-tree", "-r", "-z", "--full-tree", tree).split(b"\0"):
        if not entry:
            continue
        metadata, raw_path = entry.split(b"\t", 1)
        mode, kind, oid = metadata.decode("ascii").split()
        yield mode, kind, oid, raw_path.decode("utf-8", errors="surrogateescape")


def audit_revisions(repo: Path, revisions: list[str], policy: Policy) -> set[tuple[str, str]]:
    trees: set[str] = set()
    commits: set[str] = set()
    issues: set[tuple[str, str]] = set()
    checked_tags: dict[str, str | None] = {}
    for revision in revisions:
        commit = peel_tags(repo, resolve_revision(repo, revision), policy, issues, checked_tags)
        if commit is None:
            continue
        output = git(repo, "rev-list", "--format=%H %T", "--no-commit-header", commit, "--")
        for line in output.decode("ascii").splitlines():
            commit_oid, tree_oid = line.split()
            commits.add(commit_oid)
            trees.add(tree_oid)
    for commit in sorted(commits):
        _contents, reasons = inspect_object(repo, commit, "commit", policy)
        issues.update(("<commit " + commit + ">", reason) for reason in reasons)
    checked_blobs: dict[str, tuple[str, ...]] = {}
    for tree in sorted(trees):
        for mode, kind, oid, path in tree_entries(repo, tree):
            issues.update((path, "path contains " + reason) for reason in marker_reasons(path))
            if not path_allowed(path, policy.allowed_paths):
                issues.add((path, "path is outside allowed_paths"))
            if kind != "blob" or mode not in ("100644", "100755"):
                issues.add((path, "symlink, gitlink, or unsupported file mode"))
                continue
            if oid not in checked_blobs:
                _contents, checked_blobs[oid] = inspect_object(repo, oid, "blob", policy)
            issues.update((path, reason) for reason in checked_blobs[oid])
    return issues


def forbidden_source_ref(ref: str) -> bool:
    return ref == "refs/heads/master" or ref.startswith(("refs/heads/local/", "refs/heads/archive/"))


def push_revisions(lines: list[str]) -> list[str]:
    revisions = []
    for line in lines:
        fields = line.split()
        if len(fields) != 4:
            raise AuditError("malformed pre-push record")
        local_ref, local_oid, remote_ref, remote_oid = fields
        if not OBJECT_ID.fullmatch(local_oid) or not OBJECT_ID.fullmatch(remote_oid):
            raise AuditError("malformed pre-push object ID")
        if set(local_oid) == {"0"}:
            continue
        if forbidden_source_ref(local_ref):
            raise AuditError("pushing master, local/*, or archive/* source branches is forbidden")
        if marker_reasons(local_ref) or marker_reasons(remote_ref):
            raise AuditError("push reference contains a credential marker")
        revisions.append(local_oid)
    return revisions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--revision", default=None, help="audit this ref and its complete history")
    group.add_argument("--pre-push", action="store_true", help="read Git pre-push records from stdin")
    args = parser.parse_args(argv)
    try:
        repo = repository_root(Path.cwd())
        policy = load_policy(repo)
        revisions = push_revisions(sys.stdin.read().splitlines()) if args.pre_push else [args.revision or "HEAD"]
        issues = audit_revisions(repo, revisions, policy)
    except (AuditError, OSError, UnicodeError, ValueError) as error:
        reason = str(error) if isinstance(error, AuditError) else "local audit could not be completed"
        print("FAIL: " + reason, file=sys.stderr)
        return 1
    for path, reason in sorted(issues):
        for _label, pattern in TOKEN_PATTERNS:
            path = pattern.sub("[REDACTED]", path)
        print("FAIL: " + json.dumps(path, ensure_ascii=True) + ": " + reason)
    if issues:
        return 1
    print("PASS: all requested reachable history satisfies the publication policy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
