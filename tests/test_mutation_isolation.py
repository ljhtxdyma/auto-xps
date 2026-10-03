"""Real subprocess regression cases for mutation isolation and fail-closed verdicts."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def mutation():
    spec = importlib.util.spec_from_file_location("mutation_under_test", ROOT / "quality/mutation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def project(tmp_path, test="from tiny import answer\ndef test_value():\n    assert answer() == 4\n"):
    source = tmp_path / "src/tiny.py"
    source.parent.mkdir()
    source.write_text("def answer():\n    return 4\n", encoding="utf-8")
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_value.py").write_text(test, encoding="utf-8")
    cache = source.parent / "__pycache__/keep.bin"
    cache.parent.mkdir()
    cache.write_bytes(b"existing-cache")
    config = {"paths": {"src_dirs": ["src"], "test_dirs": ["tests"]}}
    return source, config


def file_bytes(root):
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_real_kill_baseline_and_imports_leave_live_tree_unchanged(mutation, tmp_path):
    source, config = project(tmp_path)
    before = file_bytes(tmp_path)
    report = mutation.run_isolated(tmp_path, config, [source],
                                   lambda text: [("four to five", text.replace("4", "5"))])
    assert report["passed"] is True, report
    assert report["baseline"]["status"] == "passed"
    mutant, = report["mutants"]
    assert mutant["status"] == "killed"
    assert mutant["assertion_failures"] == ["tests/test_value.py::test_value"]
    assert report["baseline"]["imports"]["tiny"] == mutant["imports"]["tiny"]
    assert not Path(mutant["imports"]["tiny"]).is_relative_to(tmp_path)
    assert file_bytes(tmp_path) == before


def test_survivor_fails_even_with_successful_baseline(mutation, tmp_path):
    source, config = project(tmp_path)
    report = mutation.run_isolated(tmp_path, config, [source], lambda text: [("unchanged", text)])
    assert report["passed"] is False
    assert report["mutants"][0]["status"] == "passed"


@pytest.mark.parametrize("code", ["def answer():\n    raise RuntimeError('broken')\n",
                                  "def answer(:\n    return 5\n"])
def test_runtime_and_import_failures_are_not_assertion_kills(mutation, tmp_path, code):
    source, config = project(tmp_path)
    report = mutation.run_isolated(tmp_path, config, [source], lambda text: [("break", code)])
    assert report["passed"] is False
    assert report["mutants"][0]["status"] == "infrastructure_error"
    assert report["errors"]


@pytest.mark.parametrize("test", ["import absent_dependency\n", "",
                                   "def test_bad():\n    assert False\n",
                                   "import pytest\ndef test_skip():\n    pytest.skip('nothing')\n"])
def test_bad_empty_or_skipped_baseline_never_starts_mutations(mutation, tmp_path, test):
    source, config = project(tmp_path, test)
    report = mutation.run_isolated(tmp_path, config, [source], lambda text: [("break", text)])
    assert report["passed"] is False
    assert report["mutants"] == []
    assert report["errors"] == ["Isolated baseline did not pass"]


def test_timeout_is_infrastructure_failure_and_source_survives(mutation, tmp_path):
    source, config = project(tmp_path)
    before = file_bytes(tmp_path)
    report = mutation.run_isolated(tmp_path, config, [source],
                                   lambda text: [("hang", "def answer():\n    while True:\n        pass\n")],
                                   timeout=5)
    assert report["baseline"]["status"] == "passed", report
    assert report["mutants"][0]["status"] == "infrastructure_error"
    assert "Timed out" in report["mutants"][0]["errors"][0]
    assert file_bytes(tmp_path) == before


def test_import_from_outside_snapshot_is_rejected(mutation, tmp_path):
    source, config = project(tmp_path)
    outside = tmp_path / "outside.py"
    outside.write_text("def answer():\n    return 4\n")
    injected = ("import importlib.util, sys\n"
                f"spec=importlib.util.spec_from_file_location('tiny', {str(outside)!r})\n"
                "module=importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(module)\nsys.modules['tiny']=module\n"
                "def test_value():\n    assert module.answer() == 4\n")
    (tmp_path / "tests/test_value.py").write_text(injected, encoding="utf-8")
    report = mutation.run_isolated(tmp_path, config, [source], lambda text: [("change", text)])
    assert report["passed"] is False
    assert report["baseline"]["status"] == "infrastructure_error"
    assert any("escaped snapshot" in error for error in report["baseline"]["errors"])


def test_no_mutations_or_out_of_tree_targets_fail(mutation, tmp_path):
    source, config = project(tmp_path)
    assert not mutation.run_isolated(tmp_path, config, [], lambda text: [])["passed"]
    assert not mutation.run_isolated(tmp_path, config, [source], lambda text: [])["passed"]
    report = mutation.run_isolated(tmp_path / "other", config, [source], lambda text: [])
    assert not report["passed"]


@pytest.mark.parametrize("code", [2, 3, 4, 5])
def test_pytest_infrastructure_exit_never_counts_as_kill(mutation, tmp_path, monkeypatch, code):
    source, config = project(tmp_path)
    output = tmp_path / "output.json"
    import pytest as pytest_module
    monkeypatch.setattr(pytest_module, "main", lambda *a, **k: code)
    request = {"root": str(tmp_path), "config": config, "modules": {"tiny": "src/tiny.py"},
               "output": str(output)}
    import sys
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "tiny", raising=False)
    assert mutation.child(request) == code
    import json
    result = json.loads(output.read_text())
    assert result["status"] == "infrastructure_error"
    assert f"Pytest infrastructure exit code: {code}" in result["errors"]
    monkeypatch.delitem(sys.modules, "tiny", raising=False)
