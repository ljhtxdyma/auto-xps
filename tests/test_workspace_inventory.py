"""Inventory must preserve files and report incomplete coverage honestly."""
import importlib.util
import json
from pathlib import Path

import pytest
from contracts import raises


@pytest.fixture
def audit():
    source = Path(__file__).resolve().parents[1] / "scripts/audit_workspace.py"
    spec = importlib.util.spec_from_file_location("audit_workspace_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_inventory_includes_hidden_build_data_and_checks_owned_python(audit, tmp_path):
    project = tmp_path / "AutoXPS"
    paths = {"AutoXPS/src/a.py": b"def f():\n    return 1\n", "AutoXPS/.git/config": b"git",
             "AutoXPS/build/old.exe": b"binary", "XPS/sample.spe": b"spectrum"}
    for name, data in paths.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    rows, errors = audit.inventory(tmp_path, project, hash_all=True)
    by_path = {row["path"]: row for row in rows}
    assert not errors and set(by_path) == set(paths)
    assert by_path["AutoXPS/src/a.py"]["inspection"] == "python-ast"
    assert by_path["AutoXPS/.git/config"]["category"] == "git-internals"
    assert by_path["XPS/sample.spe"]["category"] == "external-data"
    assert all(len(row["sha256"]) == 64 for row in rows)
    assert all((tmp_path / name).read_bytes() == data for name, data in paths.items())


def test_invalid_source_is_reported_not_silently_dropped(audit, tmp_path):
    source = tmp_path / "AutoXPS/src/broken.py"
    source.parent.mkdir(parents=True)
    source.write_text("def invalid(\n", encoding="utf-8")
    rows, errors = audit.inventory(tmp_path, tmp_path / "AutoXPS")
    assert not rows and errors[0]["path"] == "AutoXPS/src/broken.py"
    output = tmp_path / "report"
    assert audit.main(["--workspace", str(tmp_path), "--project", str(tmp_path / "AutoXPS"),
                       "--output", str(output)]) == 1
    assert json.loads((output / "summary.json").read_text(encoding="utf-8"))["errors"]


def test_directory_link_is_indexed_without_following_it(audit, tmp_path, monkeypatch):
    project = tmp_path / "AutoXPS"
    linked = project / "linked"
    linked.mkdir(parents=True)
    (linked / "should-not-read.txt").write_text("private target")
    original = audit.is_link
    monkeypatch.setattr(audit, "is_link", lambda path: path == linked or original(path))
    rows, errors = audit.inventory(tmp_path, project, hash_all=True)
    assert not errors
    assert [row["path"] for row in rows] == ["AutoXPS/linked"]
    assert rows[0]["inspection"] == "link-not-followed" and rows[0]["sha256"] == ""


def test_rejects_project_outside_workspace(audit, tmp_path):
    raises(ValueError, audit.inventory, tmp_path, tmp_path.parent, match="direct child")


def test_unreadable_files_are_visible_errors(audit, tmp_path, monkeypatch):
    project = tmp_path / "AutoXPS"
    project.mkdir()
    (project / "data.bin").write_bytes(b"x")
    def denied(path):
        raise PermissionError("cannot read")
    monkeypatch.setattr(audit, "file_digest", denied)
    rows, errors = audit.inventory(tmp_path, project, hash_all=True)
    assert not rows and errors[0]["path"] == "AutoXPS/data.bin"


def test_reports_counts_and_csv_without_changing_inputs(audit, tmp_path):
    project = tmp_path / "AutoXPS"
    project.mkdir()
    data = project / "input.json"
    data.write_text('{"sample": 1}', encoding="utf-8")
    rows, errors = audit.inventory(tmp_path, project)
    result = audit.write_reports(tmp_path / "reports", rows, errors, tmp_path)
    assert result["files"] == 1 and result["hashed_files"] == 1
    assert result["inspections"] == {"json-parse": 1}
    assert "input.json" in (tmp_path / "reports/files.csv").read_text(encoding="utf-8-sig")
    assert data.read_text() == '{"sample": 1}'
