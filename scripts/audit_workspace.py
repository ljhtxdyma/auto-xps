"""Read-only workspace inventory; never follow links or remove project assets."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import tokenize

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("path", "category", "bytes", "mtime_utc", "sha256", "inspection", "note")
TEXT_CATEGORIES = {"source", "tests", "tooling", "documentation", "configuration", "vendored-code"}


def is_link(path: Path) -> bool:
    # is_junction is only available from Python 3.12; retain the 3.11 contract.
    return path.is_symlink() or bool(path.lstat().st_file_attributes & 0x400) if os.name == "nt" else path.is_symlink()


def classify(relative: Path, project_name: str) -> str:
    """Classify by ownership and lifecycle, retaining every physical file."""
    parts = relative.parts
    if ".git" in parts:
        return "git-internals"
    if any(p in {".venv", "wheel-venv", "site-packages"} for p in parts):
        return "environment"
    if any(p in {"__pycache__", ".pytest_cache", ".ruff_cache", ".serena"} for p in parts):
        return "cache-or-local-context"
    if parts[0] != project_name:
        return "external-data" if parts[0] in {"XPS", "Experiment"} else "external-reference"
    folder = parts[1] if len(parts) > 1 else ""
    return {"src": "source", "tests": "tests", "scripts": "tooling",
            "quality": "tooling", "docs": "documentation", "data": "project-data",
            "autoxps_vamas": "vendored-code", "build": "build-artifact",
            "dist": "release-artifact"}.get(folder, "configuration")


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_structure(path: Path, category: str) -> tuple[str, str]:
    """Structural checks are deliberately not labelled human content reviews."""
    if category not in TEXT_CATEGORIES:
        return "metadata", ""
    if path.suffix == ".py":
        with tokenize.open(path) as stream:
            tree = ast.parse(stream.read(), filename=str(path))
        return "python-ast", f"{sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(tree))} functions"
    if path.suffix == ".json" and path.stat().st_size <= 16 * 1024 * 1024:
        with path.open(encoding="utf-8-sig") as stream:
            value = json.load(stream)
        return "json-parse", type(value).__name__
    return "metadata", ""


def describe(path: Path, workspace: Path, project_name: str, hash_all: bool) -> dict:
    relative = path.relative_to(workspace)
    category = classify(relative, project_name)
    info = path.lstat()
    row = dict(zip(FIELDS, (relative.as_posix(), category, info.st_size,
                           datetime.fromtimestamp(info.st_mtime, timezone.utc).isoformat(), "", "metadata", "")))
    if is_link(path):
        row.update(inspection="link-not-followed", note="Target deliberately not read")
        return row
    before = (info.st_size, info.st_mtime_ns)
    if hash_all or category in TEXT_CATEGORIES or (category == "project-data" and info.st_size <= 16 * 1024 * 1024):
        row["sha256"] = file_digest(path)
    row["inspection"], row["note"] = inspect_structure(path, category)
    after = path.stat()
    if before != (after.st_size, after.st_mtime_ns):
        raise OSError("File changed during inventory; rerun after writers finish")
    return row


def inventory(workspace: Path, project: Path, hash_all: bool = False) -> tuple[list[dict], list[dict]]:
    workspace, project = workspace.resolve(), project.resolve()
    if project.parent != workspace or not project.is_dir():
        raise ValueError("Project must be an existing direct child of workspace")
    rows, errors = [], []

    def failed(error):
        errors.append({"path": str(error.filename or ""), "error": str(error)})

    for directory, folders, files in os.walk(workspace, followlinks=False, onerror=failed):
        base = Path(directory)
        links = [name for name in folders if is_link(base / name)]
        folders[:] = sorted(set(folders) - set(links))
        for name in sorted(files + links):
            path = base / name
            try:
                rows.append(describe(path, workspace, project.name, hash_all))
            except (OSError, UnicodeError, SyntaxError, ValueError) as error:
                errors.append({"path": path.relative_to(workspace).as_posix(), "error": str(error)})
    return rows, errors


def write_reports(output: Path, rows: list[dict], errors: list[dict], workspace: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    with (output / "files.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = {"workspace": str(workspace.resolve()), "scanned_at_utc": datetime.now(timezone.utc).isoformat(),
               "files": len(rows), "bytes": sum(row["bytes"] for row in rows),
               "hashed_files": sum(bool(row["sha256"]) for row in rows),
               "categories": dict(sorted(Counter(row["category"] for row in rows).items())),
               "inspections": dict(sorted(Counter(row["inspection"] for row in rows).items())),
               "errors": errors,
               "scope": "All filesystem entries indexed; links not followed. AST/JSON checks and hashes are not a manual semantic review. Reports describe the scan before these output files were written."}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT.parent)
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "build/workspace-audit")
    parser.add_argument("--hash-all", action="store_true", help="Read every regular file for SHA256, including data and dependencies")
    args = parser.parse_args(argv)
    rows, errors = inventory(args.workspace, args.project, args.hash_all)
    summary = write_reports(args.output, rows, errors, args.workspace)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
