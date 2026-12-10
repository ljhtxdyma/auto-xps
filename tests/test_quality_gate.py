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
    # errors="replace"：严格解码失败时输出成了 None，断言报的就是 TypeError（见 test_contracts.py）
    result = subprocess.run(
        ["cmd.exe", "/d", "/c", str(ROOT / "quality/check.cmd"), "--help"],
        capture_output=True, encoding="utf-8", errors="replace", timeout=30,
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


@pytest.fixture
def subset():
    saved_path, saved_modules = list(sys.path), dict(sys.modules)
    spec = importlib.util.spec_from_file_location(
        "mutation_subset_under_test", ROOT / "scripts/run_mutation_subset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    sys.path[:] = saved_path
    for name in set(sys.modules) - set(saved_modules):
        del sys.modules[name]


def tiny_project(subset, tmp_path, source="def answer():\n    return 4\n"):
    """最小的可变异项目（同 tests/test_mutation_isolation.py）；脚本的根目录和
    结论日志都指向这个临时目录。"""
    path = tmp_path / "src/tiny.py"
    path.parent.mkdir()
    path.write_text(source, encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_value.py").write_text(
        "from tiny import answer\ndef test_value():\n    assert answer() == 4\n", encoding="utf-8")
    (tmp_path / "quality").mkdir()
    shutil.copyfile(ROOT / "quality/mutation.py", tmp_path / "quality/mutation.py")
    subset.ROOT = tmp_path
    subset.JOURNAL = tmp_path / "build" / "mutation-subset.json"
    return path


PASSED = {"status": "passed", "errors": []}
KILLED = {"status": "killed", "errors": [], "assertion_failures": ["tests/test_value.py::test_value"]}
SURVIVOR = {"status": "passed", "errors": []}
TIMEOUT = {"status": "infrastructure_error", "errors": ["Timed out after 300 seconds"]}
LEAK = {"status": "infrastructure_error",
        "errors": ["call error: tests/test_value.py::test_value: RuntimeError"]}
INTERRUPT = "interrupt"


class FakeEngine:
    """按剧本逐轮给出结果的假引擎：`_ignore` 与真引擎同名同义（至少同样忽略
    build/，结论日志在那里），状态行的打印格式也与真引擎一致。"""

    def __init__(self, rounds):
        self.rounds, self.submitted = list(rounds), []

    _ignore = staticmethod(lambda directory, names: set(names) & {"build"})

    def run_isolated(self, root, cfg, files, make_mutants):
        labels = [label for file in files
                  for label, _ in make_mutants(file.read_text(encoding="utf-8"))]
        self.submitted.append(labels)
        baseline, *rows = self.rounds.pop(0)
        report = {"baseline": baseline, "errors": [], "mutants": []}
        if baseline["status"] != "passed":
            report["errors"].append("Isolated baseline did not pass")
        for label, row in zip(labels, rows):
            if row is INTERRUPT:
                raise KeyboardInterrupt
            print(f"  [{row['status']}] src\\tiny.py: {label}", flush=True)
            report["mutants"].append(dict(row, file="src/tiny.py", mutation=label))
            if row["status"] == "infrastructure_error":
                report["errors"].append("Mutation infrastructure failed")
                break
        return report


def test_mutation_subset_script_resumes_from_its_journal(subset, tmp_path, capsys):
    """结论一得出就落盘：同一棵源码树上的第二次运行只沿用，不再跑引擎；
    源码一变，旧结论作废，重新跑。"""
    source = tiny_project(subset, tmp_path)
    assert subset.main([str(source)]) == 0
    output = capsys.readouterr().out
    assert "MUTATION_SUBSET: PASS" in output and "[killed]" in output
    journal = json.loads(subset.JOURNAL.read_text(encoding="utf-8"))
    assert [row[3] for row in journal["decisions"]] == ["killed"]
    assert subset.main([str(source)]) == 0
    output = capsys.readouterr().out
    assert "[killed]" not in output and "1 个在同一棵源码树上已有结论" in output
    assert "Isolated mutations: 1, assertion kills: 1（其中 1 个沿用之前的结论）" in output
    assert "MUTATION_SUBSET: PASS" in output
    source.write_text("def answer():\n    return 5\n", encoding="utf-8")
    (tmp_path / "tests/test_value.py").write_text(
        "from tiny import answer\ndef test_value():\n    assert answer() == 5\n", encoding="utf-8")
    assert subset.main([str(source)]) == 0
    output = capsys.readouterr().out
    assert "之前的结论不再沿用" in output and "[killed]" in output


def test_mutation_subset_journal_merges_what_another_process_recorded(subset, tmp_path):
    """两个进程在同一棵源码树上跑不同的模块时共用一个结论文件：写入时并入对方
    已记下的结论，不互相覆盖；源码树变了的旧结论不并入，写坏的文件当作没有。"""
    subset.JOURNAL = tmp_path / "build" / "mutation-subset.json"
    first = {("src/a.py", "x", "1"): "killed"}
    subset.save_journal("tree", first)
    other = json.loads(subset.JOURNAL.read_text(encoding="utf-8"))
    other["decisions"].append(["src/b.py", "y", "2", "killed"])
    subset.JOURNAL.write_text(json.dumps(other), encoding="utf-8")  # 另一个进程的写入
    mine = {("src/a.py", "z", "3"): "killed"}
    subset.save_journal("tree", mine)
    assert sorted(mine) == [("src/a.py", "x", "1"), ("src/a.py", "z", "3"), ("src/b.py", "y", "2")]
    stored, decisions = subset.read_journal()
    assert stored == "tree" and decisions == mine
    fresh = {("src/c.py", "w", "4"): "killed"}
    subset.save_journal("another tree", fresh)
    assert len(fresh) == 1 and subset.load_journal("another tree") == fresh
    assert subset.load_journal("tree") == {}  # 源码树变了：不沿用
    subset.JOURNAL.write_text('{"fingerprint": "tree", "decisi', encoding="utf-8")  # 写到一半断电
    assert subset.load_journal("tree") == {}


def five_mutants(subset, source):
    labels = [label for label, _ in subset.run_checks.make_mutants(source.read_text(encoding="utf-8"))]
    assert len(labels) == 5
    return labels


def test_mutation_subset_script_retries_only_timeouts_and_only_what_is_undecided(
        subset, tmp_path, capsys, monkeypatch):
    """超时（电脑睡眠、机器被占用）只重跑超时的那一个，已得出的结论不重跑。"""
    source = tiny_project(subset, tmp_path, "def answer():\n    return 4 + 3 - 2\n")
    labels = five_mutants(subset, source)
    engine = FakeEngine([[PASSED, KILLED, KILLED, TIMEOUT], [PASSED, KILLED, KILLED, KILLED]])
    monkeypatch.setattr(subset, "load_engine", lambda: engine)
    assert subset.main([str(source)]) == 0
    output = capsys.readouterr().out
    assert "[重跑 1/2]" in output
    assert "Isolated mutations: 5, assertion kills: 5" in output and "MUTATION_SUBSET: PASS" in output
    assert engine.submitted == [labels, labels[2:]]


def test_mutation_subset_script_retries_a_timed_out_baseline(subset, tmp_path, monkeypatch):
    source = tiny_project(subset, tmp_path)
    engine = FakeEngine([[TIMEOUT], [PASSED, KILLED]])
    monkeypatch.setattr(subset, "load_engine", lambda: engine)
    assert subset.main([str(source)]) == 0
    assert len(engine.submitted) == 2


def test_mutation_subset_script_names_the_tests_that_killed_the_baseline(subset, tmp_path, capsys, monkeypatch):
    """基线自己被测试的断言判死（错误列表是空的）：失败行列出失败的用例，不再只有“基线: []”；
    这不是超时，只跑这一轮，不重跑。"""
    source = tiny_project(subset, tmp_path)
    engine = FakeEngine([[KILLED]])
    monkeypatch.setattr(subset, "load_engine", lambda: engine)
    assert subset.main([str(source)]) == 1
    output = capsys.readouterr().out
    assert "[FAIL] 基线: ['tests/test_value.py::test_value']" in output
    assert "[重跑" not in output and "MUTATION_SUBSET: FAIL" in output
    assert len(engine.submitted) == 1


def test_mutation_subset_script_does_not_retry_other_infrastructure_errors(
        subset, tmp_path, capsys, monkeypatch):
    """泄漏之类的错误一次即判失败；重跑命令时沿用已有的结论，但不重试它。"""
    source = tiny_project(subset, tmp_path, "def answer():\n    return 4 + 3 - 2\n")
    labels = five_mutants(subset, source)
    engine = FakeEngine([[PASSED, KILLED, LEAK], [PASSED, LEAK]])
    monkeypatch.setattr(subset, "load_engine", lambda: engine)
    assert subset.main([str(source)]) == 1
    output = capsys.readouterr().out
    assert "[重跑" not in output and "RuntimeError" in output
    assert "[FAIL] Mutation stage: baseline, survivor, or infrastructure failure" in output
    assert "Isolated mutations: 5, assertion kills: 1" in output and "MUTATION_SUBSET: FAIL" in output
    assert subset.main([str(source)]) == 1
    assert engine.submitted == [labels, labels[1:]]


def test_mutation_subset_script_reports_survivors_after_running_the_rest(
        subset, tmp_path, capsys, monkeypatch):
    source = tiny_project(subset, tmp_path, "def answer():\n    return 4 + 3 - 2\n")
    labels = five_mutants(subset, source)
    engine = FakeEngine([[PASSED, KILLED, SURVIVOR, KILLED, KILLED, KILLED]])
    monkeypatch.setattr(subset, "load_engine", lambda: engine)
    assert subset.main([str(source)]) == 1
    output = capsys.readouterr().out
    assert len(engine.submitted) == 1
    assert f"[FAIL] 存活变异体: src/tiny.py: {labels[1]}" in output
    assert "Isolated mutations: 5, assertion kills: 4" in output and "MUTATION_SUBSET: FAIL" in output


def test_mutation_subset_script_stops_after_repeated_timeouts(subset, tmp_path, capsys, monkeypatch):
    """真把测试拖死的个体每次都超时：重跑 RETRIES 次后照样判失败。"""
    source = tiny_project(subset, tmp_path)
    engine = FakeEngine([[PASSED, TIMEOUT]] * (subset.RETRIES + 1))
    monkeypatch.setattr(subset, "load_engine", lambda: engine)
    assert subset.main([str(source)]) == 1
    output = capsys.readouterr().out
    assert len(engine.submitted) == subset.RETRIES + 1
    assert "Timed out after 300 seconds" in output and "MUTATION_SUBSET: FAIL" in output


def test_mutation_subset_script_keeps_decisions_made_before_an_interrupt(
        subset, tmp_path, capsys, monkeypatch):
    """Ctrl+C 打断：已经得出的结论保留，重跑同一条命令从中断处继续。"""
    source = tiny_project(subset, tmp_path, "def answer():\n    return 4 + 3 - 2\n")
    labels = five_mutants(subset, source)
    engine = FakeEngine([[PASSED, KILLED, KILLED, INTERRUPT], [PASSED, KILLED, KILLED, KILLED]])
    monkeypatch.setattr(subset, "load_engine", lambda: engine)
    assert subset.main([str(source)]) == 130
    assert "[中断]" in capsys.readouterr().out
    assert subset.main([str(source)]) == 0
    assert engine.submitted == [labels, labels[2:]]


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
        capture_output=True, encoding="utf-8", errors="replace", cwd=quality, env=env, timeout=30,
    )
    assert result.returncode == 7, result.stderr
    assert json.loads(result.stdout) == [1, "utf-8", ["中文 参数"]]
    assert result.stderr == ""
