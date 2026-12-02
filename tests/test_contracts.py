"""契约包装自身：调用阶段报断言失败；夹具阶段的失败延后到调用阶段，由运行器计为检出。"""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import contracts

TESTS = Path(__file__).resolve().parent


def boom():
    raise RuntimeError("被测代码坏了")


def quiet(value):
    return value * 2


def refuse(kind=ValueError, message="拒绝"):
    def function():
        raise kind(message)
    return function


def test_require_passes_when_the_condition_holds_and_fails_otherwise():
    contracts.enter_phase("call")
    assert contracts.require(True, "不应报出") is True
    with pytest.raises(AssertionError, match="两条谱都应进入工作区"):
        contracts.require(False, "两条谱都应进入工作区")
    contracts.enter_phase("setup")
    assert not contracts.require(False, "夹具中的条件不成立")
    contracts.enter_phase("call")
    with pytest.raises(AssertionError, match="夹具中的条件不成立"):
        contracts.report_setup_contracts()


def test_call_returns_the_result_and_turns_an_exception_into_an_assertion():
    contracts.enter_phase("call")
    assert contracts.call(quiet, 3) == 6
    with pytest.raises(AssertionError, match="boom") as caught:
        contracts.call(boom)
    assert "boom 不应抛异常，实际抛出 RuntimeError: 被测代码坏了" in str(caught.value)
    assert isinstance(caught.value.__cause__, RuntimeError)


def test_raises_returns_the_expected_exception_and_reports_every_other_outcome():
    contracts.enter_phase("call")
    error = contracts.raises(ValueError, refuse(), match="拒")
    assert str(error) == "拒绝"
    assert isinstance(contracts.raises(Exception, refuse()), ValueError)  # 父类契约同样成立
    with pytest.raises(AssertionError, match="不匹配") as mismatch:
        contracts.raises(ValueError, refuse(), match="重叠")
    assert "'拒绝' 不匹配 '重叠'" in str(mismatch.value)
    with pytest.raises(AssertionError, match="实际抛出 TypeError: 拒绝") as wrong:
        contracts.raises(ValueError, refuse(TypeError))
    assert "function 应抛 ValueError" in str(wrong.value)
    with pytest.raises(AssertionError, match="实际未抛异常") as silent:
        contracts.raises(ValueError, quiet, 1)
    assert "quiet 应抛 ValueError" in str(silent.value)


def test_an_interpreter_exit_counts_as_an_unexpected_outcome():
    """sys.exit 不是 Exception 的子类：入口函数意外退出、或该抛其他异常时退出，同样是断言失败。"""
    def leave(code=2):
        raise SystemExit(code)

    contracts.enter_phase("call")
    with pytest.raises(AssertionError, match="leave 不应退出程序，实际 SystemExit: 2"):
        contracts.call(leave)
    assert contracts.raises(SystemExit, leave).code == 2
    with pytest.raises(AssertionError, match="leave 应抛 ValueError，实际退出 SystemExit: 0"):
        contracts.raises(ValueError, leave, 0)


def test_failures_recorded_while_a_fixture_runs_are_reported_once_per_test():
    contracts.enter_phase("setup")
    contracts.call(boom)
    assert not contracts.raises(ValueError, quiet, 1)
    contracts.enter_phase("call")
    with pytest.raises(AssertionError) as caught:
        contracts.report_setup_contracts()
    assert "boom 不应抛异常" in str(caught.value)
    assert "quiet 应抛 ValueError，实际未抛异常" in str(caught.value)
    contracts.report_setup_contracts()  # 已报出的不重复
    contracts.enter_phase("setup")
    contracts.call(boom)
    contracts.enter_phase("setup")  # 下一个用例从干净的记录开始
    contracts.enter_phase("call")
    contracts.report_setup_contracts()


def test_a_failed_fixture_call_leaves_a_placeholder_that_later_tests_can_only_fail_on():
    """作用域夹具会原样缓存失败调用的返回值。后续用例拿到占位值后，对它的任何使用都是
    断言失败，而不是对 None 取属性的 AttributeError（运行器把它当作基础设施错误）。"""
    contracts.enter_phase("setup")
    placeholder = contracts.call(boom)
    contracts.enter_phase("call")
    with pytest.raises(AssertionError, match="夹具中的契约失败"):
        contracts.report_setup_contracts()  # 第一个用例：延后报出
    for use in (lambda: placeholder.attribute, lambda: placeholder[0], lambda: placeholder(),
                lambda: list(placeholder), lambda: len(placeholder), lambda: bool(placeholder)):
        with pytest.raises(AssertionError, match="boom 不应抛异常"):
            use()
    with pytest.raises(AssertionError, match="boom 不应抛异常"):
        with placeholder:
            pass
    contracts.enter_phase("setup")  # 夹具链里再用到它：仍只记录，延后到调用阶段
    chained = placeholder.attribute
    assert not chained and list(chained) == [] and len(chained) == 0
    contracts.enter_phase("call")
    with pytest.raises(AssertionError, match="boom 不应抛异常"):
        contracts.report_setup_contracts()
    contracts.enter_phase("call")


def test_the_runner_sees_a_fixture_contract_failure_as_a_call_phase_assertion(tmp_path):
    # 子进程自带 pytest.ini：没有配置文件时 pytest 9 把调用目录当作根目录，并逐级收集
    # %TEMP% 的所有上级目录，其他程序在那里增删条目就会让收集报 FileNotFoundError。
    root = tmp_path / "demo"
    root.mkdir()
    (root / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    demo = root / "test_demo.py"
    demo.write_text(
        "import pytest\n"
        "from contracts import call\n"
        "def boom():\n"
        "    raise RuntimeError('被测代码坏了')\n"
        "@pytest.fixture\n"
        "def built():\n"
        "    return call(boom)\n"
        "def test_fixture_contract(built):\n"
        "    assert False, '夹具失败后用例不应执行'\n"
        "@pytest.fixture(scope='module')\n"
        "def shared():\n"
        "    return call(boom)\n"
        "def test_first(shared):\n"
        "    assert False, '夹具失败后用例不应执行'\n"
        "def test_second(shared):\n"
        "    assert shared.attribute == 1\n"
        "def test_body_contract():\n"
        "    call(boom)\n",
        encoding="utf-8",
    )
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "contracts",
         "-c", str(root / "pytest.ini"), str(demo)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(TESTS), os.environ.get("PYTHONPATH", "")]),
                 PYTHONIOENCODING="utf-8", PYTHONUTF8="1"),
        cwd=root,
    )
    output = run.stdout + run.stderr
    assert re.search(r"^4 failed in ", run.stdout, re.MULTILINE), output  # 四个用例都是失败（断言），不是报错
    assert "夹具中的契约失败" in output and "boom 不应抛异常，实际抛出 RuntimeError: 被测代码坏了" in output, output
    assert "夹具失败后用例不应执行" not in output, output
    assert "AttributeError" not in output and " shared " not in output, output  # 作用域夹具的后续用例同样不是报错
