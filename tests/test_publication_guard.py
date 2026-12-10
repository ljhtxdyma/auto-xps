"""Publication guards inspect real local Git objects, including deleted history."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_publication.py"
SPEC = importlib.util.spec_from_file_location("publication_guard_under_test", SCRIPT)
guard = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = guard
SPEC.loader.exec_module(guard)
ZERO = "0" * 40


def git(repo, *args, input=None, raw=False):
    environment = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull,
                   "GIT_CONFIG_NOSYSTEM": "1", "GIT_ALLOW_PROTOCOL": ""}
    result = subprocess.run(["git", "-C", str(repo), *args], input=input,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env=environment, check=True)
    return result.stdout if raw else result.stdout.decode().strip()


def write_policy(repo, *, paths=None, limit=50_000_000, denied=None):
    paths = paths if paths is not None else ["README.md", "publication.toml", "src/**"]
    content = ("[publication]\nallowed_paths = " + json.dumps(paths) + "\n"
               + "max_file_bytes = " + str(limit) + "\n"
               + "denied_sha256 = " + json.dumps(denied or []) + "\n")
    (repo / "publication.toml").write_text(content, encoding="utf-8")


@pytest.fixture
def repo(tmp_path):
    directory = tmp_path / "repo"
    directory.mkdir()
    git(directory, "init", "-b", "main")
    git(directory, "config", "user.name", "Publication test")
    git(directory, "config", "user.email", "test@example.invalid")
    git(directory, "config", "core.hooksPath", ".no-hooks")
    write_policy(directory)
    (directory / "README.md").write_text("Safe public source\n", encoding="utf-8")
    commit(directory)
    return directory


def commit(repo):
    git(repo, "add", "--all")
    git(repo, "commit", "-m", "fixture")
    return git(repo, "rev-parse", "HEAD")


def write_file(repo, path, contents):
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(contents)
    return target


def audit(repo, *args, input=None):
    # errors="replace"：严格解码失败时 stdout、stderr 会成了 None，断言报的就是 TypeError（见 test_contracts.py）
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=repo,
                          input=input, text=True, encoding="utf-8", errors="replace",
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)


def test_safe_root_and_revision_from_nested_directory(repo):
    write_file(repo, "src/sub/module.py", b"VALUE = 1\n")
    sha = commit(repo)
    result = audit(repo / "src", "--revision", sha)
    assert result.returncode == 0
    assert "PASS" in result.stdout


def test_deleted_private_file_is_rejected_from_history(repo):
    path = write_file(repo, "data/knowledge/private.pdf", b"private book fixture")
    commit(repo)
    path.unlink()
    commit(repo)
    result = audit(repo)
    assert result.returncode == 1
    assert "data/knowledge/private.pdf" in result.stdout
    assert "private book fixture" not in result.stdout + result.stderr


def test_old_private_history_does_not_affect_independent_safe_ref(repo):
    safe = git(repo, "rev-parse", "HEAD")
    write_file(repo, "data/datasets/private.h5", b"private")
    commit(repo)
    assert audit(repo, "--revision", safe).returncode == 0
    assert audit(repo).returncode == 1


def test_rename_into_allowed_directory_does_not_bypass_content_digest(repo):
    contents = b"\xff\x00renamed private binary fixture"
    write_policy(repo, denied=[hashlib.sha256(contents).hexdigest()])
    write_file(repo, "src/renamed.bin", contents)
    commit(repo)
    result = audit(repo)
    assert result.returncode == 1
    assert "content matches denied_sha256" in result.stdout
    assert "renamed private binary fixture" not in result.stdout + result.stderr


def test_file_size_limit_applies_to_old_blobs(repo):
    write_policy(repo, limit=512)
    target = write_file(repo, "src/large.bin", b"x" * 513)
    commit(repo)
    target.write_bytes(b"small now")
    commit(repo)
    result = audit(repo)
    assert result.returncode == 1
    assert "src/large.bin" in result.stdout
    assert "exceeds max_file_bytes" in result.stdout


@pytest.mark.parametrize("mode", ["120000", "160000"])
def test_symlinks_and_gitlinks_rejected_without_windows_symlink_privilege(repo, mode):
    oid = git(repo, "rev-parse", "HEAD") if mode == "160000" else git(
        repo, "hash-object", "-w", "--stdin", input=b"../../outside")
    git(repo, "update-index", "--add", "--cacheinfo", f"{mode},{oid},src/linked")
    git(repo, "commit", "-m", "mode fixture")
    result = audit(repo)
    assert result.returncode == 1
    assert "unsupported file mode" in result.stdout


@pytest.mark.parametrize("token", [
    "ghp" + "_" + "a" * 36,
    "github" + "_pat_" + "a" * 60,
    "AK" + "IA" + "A" * 16,
    "AS" + "IA" + "B" * 16,
    "-----BEGIN " + "PRIVATE KEY-----",
    "-----BEGIN " + "OPENSSH PRIVATE KEY-----",
])
def test_token_markers_fail_and_never_echo_secret(repo, token):
    write_file(repo, "src/innocent.py", ("fixture = " + token).encode())
    commit(repo)
    result = audit(repo)
    assert result.returncode == 1
    assert "marker" in result.stdout
    assert token not in result.stdout + result.stderr


def test_non_utf8_prefix_does_not_conceal_ascii_secret_marker(repo):
    token = "ghp" + "_" + "a" * 36
    write_file(repo, "src/mixed.bin", b"\xff\x00" + token.encode())
    commit(repo)
    result = audit(repo)
    assert result.returncode == 1
    assert "token marker" in result.stdout
    assert token not in result.stdout + result.stderr


def test_secret_looking_path_is_redacted_in_failure_output(repo):
    token = "ghp" + "_" + "a" * 36
    write_file(repo, "private/" + token + ".txt", token.encode())
    commit(repo)
    result = audit(repo)
    assert result.returncode == 1
    assert token not in result.stdout + result.stderr
    assert "[REDACTED]" in result.stdout


def test_allowed_path_cannot_publish_a_credential_in_its_name(repo):
    token = "ghp" + "_" + "d" * 36
    write_file(repo, "src/" + token + ".py", b"safe contents")
    commit(repo)
    result = audit(repo)
    assert result.returncode == 1
    assert "path contains" in result.stdout
    assert token not in result.stdout + result.stderr


def test_guard_own_source_tests_and_hook_do_not_trigger_token_patterns(repo):
    root = SCRIPT.parent.parent
    for source in (SCRIPT, Path(__file__), root / ".githooks" / "pre-push"):
        write_file(repo, "src/" + source.name, source.read_bytes())
    commit(repo)
    assert audit(repo).returncode == 0


def test_hook_has_lf_bytes_and_python_pre_push_entrypoint():
    contents = (SCRIPT.parent.parent / ".githooks" / "pre-push").read_bytes()
    assert contents.startswith(b"#!/bin/sh\n")
    assert b"\r" not in contents
    assert b"scripts/check_publication.py --pre-push" in contents


def test_multiple_push_records_include_all_non_deleted_sources(repo):
    safe = git(repo, "rev-parse", "HEAD")
    write_file(repo, "data/private.txt", b"private")
    bad = commit(repo)
    records = (f"refs/heads/main {safe} refs/heads/main {ZERO}\n"
               f"refs/tags/v1 {bad} refs/tags/v1 {ZERO}\n")
    result = audit(repo, "--pre-push", input=records)
    assert result.returncode == 1
    assert "data/private.txt" in result.stdout


def test_old_commit_metadata_token_cannot_hide_behind_clean_latest_message(repo):
    token = "ghp" + "_" + "b" * 36
    git(repo, "commit", "--allow-empty", "-m", "synthetic " + token)
    sensitive_commit = git(repo, "rev-parse", "HEAD")
    git(repo, "commit", "--allow-empty", "-m", "clean latest metadata")
    result = audit(repo)
    assert result.returncode == 1
    assert "<commit " + sensitive_commit + ">" in result.stdout
    assert token not in result.stdout + result.stderr
    assert "synthetic" not in result.stdout + result.stderr


def test_safe_annotated_tag_and_nested_safe_tags_pass(repo):
    git(repo, "tag", "-a", "inner", "-m", "safe release note")
    git(repo, "tag", "-a", "outer", "inner", "-m", "safe outer note")
    assert audit(repo, "--revision", "inner").returncode == 0
    assert audit(repo, "--revision", "outer").returncode == 0
    oid = git(repo, "rev-parse", "outer")
    record = f"refs/tags/outer {oid} refs/tags/outer {ZERO}\n"
    assert audit(repo, "--pre-push", input=record).returncode == 0


@pytest.mark.parametrize("nested", [False, True])
def test_annotated_tag_metadata_token_is_checked_before_peeling(repo, nested):
    token = "github" + "_pat_" + "c" * 60
    git(repo, "tag", "-a", "inner", "-m", "synthetic tag " + token)
    sensitive_tag = git(repo, "rev-parse", "inner")
    ref = "inner"
    if nested:
        git(repo, "tag", "-a", "middle", "inner", "-m", "safe middle")
        git(repo, "tag", "-a", "outer", "middle", "-m", "safe outer")
        ref = "outer"
    oid = git(repo, "rev-parse", ref)
    record = f"refs/tags/{ref} {oid} refs/tags/{ref} {ZERO}\n"
    for result in (audit(repo, "--revision", ref), audit(repo, "--pre-push", input=record)):
        assert result.returncode == 1
        assert "<tag " + sensitive_tag + ">" in result.stdout
        assert token not in result.stdout + result.stderr
        assert "synthetic tag" not in result.stdout + result.stderr


@pytest.mark.parametrize("kind", ["commit", "tag"])
def test_denied_content_digest_applies_to_git_metadata(repo, kind):
    ref = "HEAD"
    if kind == "tag":
        git(repo, "tag", "-a", "release", "-m", "restricted release note fixture")
        ref = "release"
    contents = git(repo, "cat-file", kind, ref, raw=True)
    write_policy(repo, denied=[hashlib.sha256(contents).hexdigest()])
    result = audit(repo, "--revision", ref)
    assert result.returncode == 1
    assert "content matches denied_sha256" in result.stdout
    assert "restricted release note fixture" not in result.stdout + result.stderr


def test_oversized_annotated_tag_is_rejected_without_echoing_message(repo):
    write_policy(repo, limit=512)
    git(repo, "tag", "-a", "large", "-m", "unprinted large note " + "x" * 600)
    result = audit(repo, "--revision", "large")
    assert result.returncode == 1
    assert "exceeds max_file_bytes" in result.stdout
    assert "unprinted large note" not in result.stdout + result.stderr


@pytest.mark.parametrize("branch", ["master", "local/private", "archive/old"])
def test_private_source_branch_names_are_rejected_even_for_safe_objects(repo, branch):
    sha = git(repo, "rev-parse", "HEAD")
    record = f"refs/heads/{branch} {sha} refs/heads/main {ZERO}\n"
    result = audit(repo, "--pre-push", input=record)
    assert result.returncode == 1
    assert "source branches is forbidden" in result.stderr


def test_pre_push_safe_updates_deletions_and_empty_input(repo):
    sha = git(repo, "rev-parse", "HEAD")
    records = (f"refs/heads/main {sha} refs/heads/main {ZERO}\n"
               f"(delete) {ZERO} refs/heads/master {sha}\n")
    assert audit(repo, "--pre-push", input=records).returncode == 0
    assert audit(repo, "--pre-push", input="").returncode == 0


@pytest.mark.parametrize("source,destination", [
    ("refs/heads/{token}", "refs/heads/main"),
    ("refs/heads/main", "refs/heads/{token}"),
    ("refs/tags/{token}", "refs/tags/{token}"),
])
def test_push_ref_names_cannot_publish_credentials(repo, source, destination):
    token = "ghp" + "_" + "e" * 36
    sha = git(repo, "rev-parse", "HEAD")
    record = f"{source.format(token=token)} {sha} {destination.format(token=token)} {ZERO}\n"
    result = audit(repo, "--pre-push", input=record)
    assert result.returncode == 1
    assert "credential marker" in result.stderr
    assert token not in result.stdout + result.stderr


def test_deleting_a_sensitive_named_remote_ref_is_permitted(repo):
    token = "ghp" + "_" + "f" * 36
    sha = git(repo, "rev-parse", "HEAD")
    record = f"(delete) {ZERO} refs/tags/{token} {sha}\n"
    result = audit(repo, "--pre-push", input=record)
    assert result.returncode == 0
    assert token not in result.stdout + result.stderr


@pytest.mark.parametrize("record", ["bad\n", "a invalid b invalid\n", "\n"])
def test_malformed_push_records_fail_closed(repo, record):
    assert audit(repo, "--pre-push", input=record).returncode == 1


@pytest.mark.parametrize("config", [
    "not a toml file", "[publication]\n", "publication = []",
    '[publication]\nallowed_paths=[]\nmax_file_bytes=100',
    '[publication]\nallowed_paths=["src/**"]\nmax_file_bytes=true',
    '[publication]\nallowed_paths=["src/**"]\nmax_file_bytes=0',
    '[publication]\nallowed_paths=["../**"]\nmax_file_bytes=100',
    '[publication]\nallowed_paths=["**"]\nmax_file_bytes=100',
    '[publication]\nallowed_paths=["src/**"]\nmax_file_bytes=100\ndenied_sha256=["bad"]',
])
def test_invalid_policy_fails_closed(repo, config):
    (repo / "publication.toml").write_text(config, encoding="utf-8")
    result = audit(repo)
    assert result.returncode == 1
    assert "FAIL" in result.stderr
    assert "Traceback" not in result.stderr


def test_missing_policy_and_invalid_revision_fail_closed(repo):
    result = audit(repo, "--revision", "secret-ref-that-does-not-exist")
    assert result.returncode == 1
    assert "secret-ref-that-does-not-exist" not in result.stderr
    (repo / "publication.toml").unlink()
    assert audit(repo).returncode == 1


def test_shallow_repository_is_rejected(repo):
    (repo / ".git" / "shallow").write_text(git(repo, "rev-parse", "HEAD") + "\n")
    result = audit(repo)
    assert result.returncode == 1
    assert "shallow" in result.stderr


def test_legacy_grafts_are_rejected(repo):
    (repo / ".git" / "info" / "grafts").write_text(git(repo, "rev-parse", "HEAD") + "\n")
    result = audit(repo)
    assert result.returncode == 1
    assert "grafts" in result.stderr


def test_git_replace_cannot_conceal_private_history(repo):
    safe = git(repo, "rev-parse", "HEAD")
    write_file(repo, "data/private.txt", b"private")
    bad = commit(repo)
    git(repo, "replace", bad, safe)
    assert audit(repo).returncode == 1


@pytest.mark.parametrize("path,expected", [
    ("src/module.py", True), ("src/sub/module.py", True),
    ("src-other/private.py", False), ("src", False),
    ("README.md", True), ("sub/README.md", False),
    ("src/../private", False), ("/src/file", False), ("src\\file", False),
])
def test_policy_directory_boundary_and_unsafe_path_rejection(path, expected):
    assert guard.path_allowed(path, ("src/**", "README.md")) is expected


def test_component_globs_do_not_span_directories():
    assert guard.path_allowed("docs/readme.md", ("docs/*.md",))
    assert not guard.path_allowed("docs/private/readme.md", ("docs/*.md",))


def test_git_errors_never_print_process_output(monkeypatch, capsys, tmp_path):
    def failure(*args, **kwargs):
        assert kwargs["env"]["GIT_NO_LAZY_FETCH"] == "1"
        assert kwargs["env"]["GIT_ALLOW_PROTOCOL"] == ""
        return subprocess.CompletedProcess(args, 17, b"secret output", b"secret stderr")
    monkeypatch.setattr(guard.subprocess, "run", failure)
    monkeypatch.chdir(tmp_path)
    assert guard.main([]) == 1
    output = capsys.readouterr()
    assert "secret" not in output.out + output.err


def test_missing_git_fails_closed(monkeypatch, capsys, tmp_path):
    def failure(*args, **kwargs):
        raise FileNotFoundError("sensitive environment detail")
    monkeypatch.setattr(guard.subprocess, "run", failure)
    monkeypatch.chdir(tmp_path)
    assert guard.main([]) == 1
    output = capsys.readouterr()
    assert "sensitive" not in output.out + output.err


def test_non_repository_fails_closed(tmp_path):
    result = audit(tmp_path)
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
