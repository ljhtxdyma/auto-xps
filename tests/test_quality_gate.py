"""Quality gate self-tests: discovery, coverage evidence, and Windows entry."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def gate():
    spec = importlib.util.spec_from_file_location("quality_gate_under_test", ROOT / "quality/run_checks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def config():
    return {
        "paths": {"src_dirs": ["src"], "test_dirs": ["tests"]},
        "thresholds": {"min_coverage": 0.85, "max_cc": 8, "max_crap": 8.0},
    }


def source_file(tmp_path, source):
    path = tmp_path / "src/example.py"
    path.parent.mkdir(exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return path


def coverage_for(path, executed, missing=()):
    return {"files": {str(path): {"executed_lines": list(executed), "missing_lines": list(missing)}}}


def test_every_function_has_one_qualified_row(gate, config, tmp_path, monkeypatch):
    source = """def outer():
    def inner():
        def deepest():
            return 1
        return deepest
    class Local:
        def method(self):
            return 2
    return inner
class Top:
    def method(self):
        def callback():
            return 3
        return callback
    class Nested:
        async def method(self):
            return 4
async def async_outer():
    async def async_inner():
        return 5
    return async_inner
"""
    path = source_file(tmp_path, source)
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    rows = gate.stage_complexity_crap(config, [path], coverage_for(path, range(1, 22)))
    expected = {
        "outer": 1, "outer.inner": 2, "outer.inner.deepest": 3,
        "outer.Local.method": 7, "Top.method": 11, "Top.method.callback": 12,
        "Top.Nested.method": 16, "async_outer": 18, "async_outer.async_inner": 19,
    }
    assert len(rows) == len(expected)
    assert {row["func"]: row["line"] for row in rows} == expected


@pytest.mark.parametrize("absolute", [False, True])
def test_coverage_paths_resolve_from_project_root(gate, config, tmp_path, monkeypatch, absolute):
    path = source_file(tmp_path, "def choose(x):\n    if x:\n        return 1\n    return 0\n")
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    elsewhere = tmp_path / "unrelated"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    key = path if absolute else path.relative_to(tmp_path)
    row, = gate.stage_complexity_crap(config, [path], coverage_for(key, [1, 2, 3], [4]))
    assert row["cov"] == pytest.approx(0.75)
    assert row["crap"] == pytest.approx(2.0625)


@pytest.mark.parametrize("data", [{"files": {}}, {"files": {"src/example.py": {"executed_lines": [], "missing_lines": []}}}])
def test_absent_coverage_never_means_fully_covered(gate, config, tmp_path, monkeypatch, data):
    path = source_file(tmp_path, "def answer():\n    return 42\n")
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    row, = gate.stage_complexity_crap(config, [path], data)
    assert row["cov"] == 0.0


def run_main(gate, config, path, cov_data, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_checks.py"])
    monkeypatch.setattr(gate, "load_config", lambda: config)
    monkeypatch.setattr(gate, "stage_tests", lambda cfg: (True, {**cov_data, "totals": {"percent_covered": 100.0}}))
    monkeypatch.setattr(gate, "collect_src_files", lambda cfg: [path])
    return gate.main()


@pytest.mark.parametrize("decisions,missing", [(8, []), (7, [17])])
def test_nested_complexity_and_partial_coverage_fail_gate(gate, config, tmp_path, monkeypatch, decisions, missing):
    source = "def outer():\n    def risky(x):\n"
    for index in range(decisions):
        source += f"        if x == {index}:\n            return {index}\n"
    source += "        return -1\n    return risky\n"
    path = source_file(tmp_path, source)
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    executed = set(range(1, len(source.splitlines()) + 1)) - set(missing)
    data = coverage_for(path, executed, missing)
    assert run_main(gate, config, path, data, monkeypatch) == 1


def test_missing_file_coverage_fails_even_for_simple_function(gate, config, tmp_path, monkeypatch):
    path = source_file(tmp_path, "def answer():\n    return 42\n")
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    assert run_main(gate, config, path, {"files": {}}, monkeypatch) == 1


@pytest.mark.parametrize("returncode", [1, 5])
def test_failed_or_empty_tests_stop_gate(gate, config, monkeypatch, returncode):
    monkeypatch.setattr(gate.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=returncode))
    assert gate.stage_tests(config) == (False, None)
    monkeypatch.setattr(sys, "argv", ["run_checks.py"])
    monkeypatch.setattr(gate, "load_config", lambda: config)
    assert gate.main() == 1


def test_test_process_uses_utf8_and_preserves_environment(gate, config, tmp_path, monkeypatch):
    path = tmp_path / "coverage.json"
    path.write_text(json.dumps({"files": {}}), encoding="utf-8")
    monkeypatch.setattr(gate, "COV_JSON", path)
    monkeypatch.setenv("PYTHONUTF8", "0")
    monkeypatch.setenv("PYTHONIOENCODING", "gbk")
    monkeypatch.setenv("AUTOXPS_GATE_TEST_MARKER", "preserved")
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(gate.subprocess, "run", run)
    assert gate.stage_tests(config) == (True, {"files": {}})
    command, kwargs = calls[0]
    assert command[:4] == [sys.executable, "-m", "pytest", "-q"]
    assert kwargs["env"]["PYTHONUTF8"] == "1"
    assert kwargs["env"]["PYTHONIOENCODING"] == "utf-8"
    assert kwargs["env"]["AUTOXPS_GATE_TEST_MARKER"] == "preserved"
    assert os.environ["PYTHONUTF8"] == "0"


def test_cmd_is_ascii_with_crlf():
    content = (ROOT / "quality/check.cmd").read_bytes()
    content.decode("ascii")
    assert b"\r\n" in content
    assert b"\n" not in content.replace(b"\r\n", b"")


def _cmd_venv_python():
    for candidate in (ROOT / ".venv/Scripts/python.exe", ROOT / ".venv/bin/python"):
        if candidate.exists():
            return candidate
    return None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows CMD entry")
def test_cmd_help_has_no_shell_errors():
    python = _cmd_venv_python()
    if python is None:
        # 公开克隆（README 的安装步骤之前）没有 .venv：这不是本测试的对象。
        # 缺 venv 时 cmd 会以本地化（中文 GBK）文本报错，见下一个测试。
        pytest.skip("project .venv not created yet")
    result = subprocess.run(
        ["cmd.exe", "/d", "/c", str(ROOT / "quality/check.cmd"), "--help"],
        capture_output=True, encoding="utf-8", timeout=30,
    )
    assert result.returncode == 0
    assert "--mutate" in result.stdout
    assert result.stderr == ""


def test_mutation_subset_script_runs_only_requested_modules():
    """子集脚本默认用内置清单；传入模块路径时只跑这些模块，
    使改动方可以对自己的模块复现变异证据。"""
    saved_path, saved_modules = list(sys.path), dict(sys.modules)
    spec = importlib.util.spec_from_file_location(
        "mutation_subset_under_test", ROOT / "scripts/run_mutation_subset.py")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        default = module.select_files([])
        assert [p.relative_to(ROOT).as_posix() for p in default] == module.SUBSET
        requested = ["src/autoxps/core/identifiability.py", "src/autoxps/core/results.py"]
        assert module.select_files(requested) == [ROOT / p for p in requested]
        # 路径不存在时在启动引擎前就以 2 退出
        assert module.main(["src/does/not/exist.py"]) == 2
    finally:
        sys.path[:] = saved_path
        for name in set(sys.modules) - set(saved_modules):
            del sys.modules[name]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows CMD entry")
def test_cmd_without_venv_reports_in_ascii(tmp_path):
    """无 .venv 的克隆：check.cmd 必须自己给出 ASCII 英文提示并以 2 退出，
    而不是让 cmd.exe 输出本地化（GBK）错误——公开 CI 在中文 Windows 上
    曾因解码 cmd 的中文报错而崩溃。"""
    gate = tmp_path / "quality"
    gate.mkdir()
    shutil.copyfile(ROOT / "quality/check.cmd", gate / "check.cmd")
    result = subprocess.run(
        ["cmd.exe", "/d", "/c", str(gate / "check.cmd"), "--help"],
        capture_output=True, timeout=30,
    )
    assert result.returncode == 2
    assert b".venv not found" in result.stderr
    result.stderr.decode("ascii")  # 不含本地化字节


@pytest.mark.skipif(sys.platform != "win32", reason="Windows CMD entry")
def test_cmd_preserves_utf8_arguments_and_failure_code(tmp_path):
    project = tmp_path / "project with spaces"
    quality = project / "quality"
    quality.mkdir(parents=True)
    (quality / "check.cmd").write_bytes((ROOT / "quality/check.cmd").read_bytes())
    venv.create(project / ".venv", with_pip=False)
    (quality / "run_checks.py").write_text(
        "import json, os, sys\n"
        "print(json.dumps([sys.flags.utf8_mode, os.environ['PYTHONIOENCODING'], sys.argv[1:]], ensure_ascii=False))\n"
        "raise SystemExit(7)\n", encoding="utf-8",
    )
    env = dict(os.environ, PYTHONUTF8="0", PYTHONIOENCODING="gbk")
    result = subprocess.run(
        ["cmd.exe", "/d", "/c", "check.cmd", "中文 参数"],
        capture_output=True, encoding="utf-8", cwd=quality, env=env, timeout=30,
    )
    assert result.returncode == 7, result.stderr
    assert json.loads(result.stdout) == [1, "utf-8", ["中文 参数"]]
    assert result.stderr == ""
