"""契约包装自身：调用阶段报断言失败；夹具阶段的失败中止夹具并延后到调用阶段，由运行器计为检出。"""
import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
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
    contracts.enter_phase("teardown")
    assert isinstance(contracts.require(False, "拆除阶段的条件不成立"), contracts._Unavailable)  # 只记录
    contracts.enter_phase("call")
    with pytest.raises(AssertionError, match="拆除阶段的条件不成立"):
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


def test_failures_outside_the_call_phase_are_reported_once_at_the_next_call_phase():
    contracts.enter_phase("teardown")  # 收集和拆除阶段：只记录，交出占位值
    assert isinstance(contracts.call(boom), contracts._Unavailable)
    assert not contracts.raises(ValueError, quiet, 1)
    contracts.enter_phase("call")
    with pytest.raises(AssertionError) as caught:
        contracts.report_setup_contracts()
    assert "boom 不应抛异常" in str(caught.value)
    assert "quiet 应抛 ValueError，实际未抛异常" in str(caught.value)
    contracts.report_setup_contracts()  # 已报出的不重复
    contracts.enter_phase("call")


def test_a_failed_contract_aborts_the_fixture_at_once():
    """夹具里第一次契约失败就中止：随后的代码不再碰到失败调用的结果。此前占位值参与运算会在
    夹具阶段抛 TypeError，运行器把它当作基础设施错误。"""
    placeholder = contracts._Unavailable("占位值不应被使用")
    contracts.enter_phase("setup")
    for failing in (lambda: contracts.call(boom), lambda: contracts.raises(ValueError, quiet, 1),
                    lambda: contracts.require(False, "条件不成立"), lambda: placeholder.attribute,
                    lambda: placeholder[0], lambda: placeholder(), lambda: len(placeholder),
                    lambda: list(placeholder), lambda: bool(placeholder), lambda: placeholder.__enter__()):
        with pytest.raises(contracts._FixtureAbort):
            failing()
    contracts.enter_phase("call")
    with pytest.raises(AssertionError, match="夹具中的契约失败") as caught:
        contracts.report_setup_contracts()
    for message in ("boom 不应抛异常", "quiet 应抛 ValueError", "条件不成立", "占位值不应被使用"):
        assert message in str(caught.value)
    contracts.report_setup_contracts()  # 已报出的不重复


def test_the_placeholder_a_test_receives_can_only_fail_on():
    """作用域夹具会原样缓存中止后的占位值。后续用例拿到它后，对它的任何使用都是断言失败，
    而不是对 None 取属性的 AttributeError（运行器把它当作基础设施错误）。"""
    placeholder = contracts._Unavailable("boom 不应抛异常")
    contracts.enter_phase("call")
    for use in (lambda: placeholder.attribute, lambda: placeholder[0], lambda: placeholder(),
                lambda: list(placeholder), lambda: len(placeholder), lambda: bool(placeholder)):
        with pytest.raises(AssertionError, match="boom 不应抛异常"):
            use()
    with pytest.raises(AssertionError, match="boom 不应抛异常"):
        with placeholder:
            pass
    contracts.enter_phase("call")


def test_the_runner_sees_fixture_contract_failures_as_call_phase_assertions(tmp_path):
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
        "@pytest.fixture\n"
        "def derived(shared):\n"
        "    return shared.attribute / 2\n"
        "def test_third(derived):\n"
        "    assert derived == 1\n"
        "@pytest.fixture\n"
        "def chained():\n"
        "    first = call(boom)\n"
        "    return first.attribute / 2\n"
        "def test_fourth(chained):\n"
        "    assert False, '夹具失败后用例不应执行'\n"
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
    assert re.search(r"^6 failed in ", run.stdout, re.MULTILINE), output  # 六个用例都是失败（断言），不是报错
    assert "夹具中的契约失败" in output and "boom 不应抛异常，实际抛出 RuntimeError: 被测代码坏了" in output, output
    assert "夹具失败后用例不应执行" not in output, output
    assert "ERROR at setup" not in output, output
    assert "AttributeError" not in output and "TypeError" not in output, output  # 夹具里失败调用的结果没有被运算


def test_an_exception_is_judged_by_whether_its_traceback_passes_through_production():
    """兜底规则只认回溯：生产代码抛出的、生产代码调用的库抛出的，算途经生产代码；只在测试
    代码里抛出的、测试代码直接调用的库抛出的、内存耗尽，不算。"""
    from autoxps.core.model import XPSRegion

    raised_in_production = contracts.raises(ValueError, XPSRegion, "x", [1.0, 2.0], [1.0])
    assert contracts.through_production(raised_in_production)
    raised_by_a_library_production_called = contracts.raises(ValueError, XPSRegion, "x", ["a", "b"], [1.0, 2.0])
    assert type(raised_by_a_library_production_called) is ValueError
    assert contracts.through_production(raised_by_a_library_production_called)
    raised_by_a_library_the_test_called = contracts.raises(TypeError, np.isfinite, np.array(["a"]))
    assert not contracts.through_production(raised_by_a_library_the_test_called)
    try:
        raise KeyError("测试自己的错误")
    except KeyError as raised_in_the_test:
        assert not contracts.through_production(raised_in_the_test)
    starved = MemoryError()
    starved.__traceback__ = raised_in_production.__traceback__  # 即使回溯在生产代码里
    assert not contracts.through_production(starved)


def test_the_package_under_test_is_production_code_wherever_it_is_installed(monkeypatch, tmp_path):
    """被测包的位置以它实际被导入的位置为准：装进 site-packages（从 wheel 验证）之后，它自己的帧
    仍是生产代码，同在 site-packages 的其他包才是库。"""
    installed = Path(os.path.normcase(str(tmp_path / "venv" / "Lib" / "site-packages")))
    monkeypatch.setattr(contracts, "_production_roots", (installed / "autoxps", installed / "autoxps_vamas"))
    assert contracts._frame_kind(str(installed / "autoxps" / "core" / "model.py")) == "production"
    assert contracts._frame_kind(str(installed / "autoxps_vamas" / "vamas.py")) == "production"
    assert contracts._frame_kind(str(installed / "numpy" / "linalg.py")) == "library"
    monkeypatch.setattr(contracts, "_production_roots", None)  # 真实位置：按当前导入到的包重新解析
    from autoxps.core import model

    package = Path(os.path.normcase(str(Path(model.__file__).resolve().parent)))
    assert any(package.is_relative_to(root) for root in contracts._package_roots())


def test_the_runner_sees_escaped_production_exceptions_as_assertions(tmp_path):
    """兜底规则在钩子里的效果：没有写契约的调用把异常留给用例、让用例退出程序、或让夹具抛出，
    运行器看到的都是调用阶段的 AssertionError；测试代码自己的异常保持原来的类型。子进程用
    一个冒充的生产模块演示，免得为此导入 torch。"""
    root = tmp_path / "escaped"
    (root / "tests").mkdir(parents=True)
    (root / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (root / "production.py").write_text(
        "import json\n"
        "def refuse():\n"
        "    raise RuntimeError('被测代码坏了')\n"
        "def leave():\n"
        "    raise SystemExit(3)\n"
        "def malformed():\n"
        "    return json.loads('{')\n",
        encoding="utf-8",
    )
    demo = root / "tests" / "test_demo.py"
    demo.write_text(
        "from pathlib import Path\n"
        "import pytest\n"
        "import contracts\n"
        "import production\n"
        "contracts._TESTS = Path(__file__).resolve().parent  # 冒充的生产模块在本目录之外\n"
        "contracts._PROJECT = Path(__file__).resolve().parents[1]\n"
        "@pytest.fixture\n"
        "def broken():\n"
        "    return production.refuse()\n"
        "def test_bare_call_that_raises():\n"
        "    production.refuse()\n"
        "def test_bare_call_that_exits():\n"
        "    production.leave()\n"
        "def test_bare_call_into_a_library_that_raises():\n"
        "    production.malformed()\n"
        "def test_fixture_with_a_bare_call_that_raises(broken):\n"
        "    assert False, '夹具失败后用例不应执行'\n"
        "def test_the_tests_own_exception_keeps_its_type():\n"
        "    raise KeyError('测试自己的错误')\n",
        encoding="utf-8",
    )
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "contracts",
         "-c", str(root / "pytest.ini"), str(demo)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(TESTS), str(root), os.environ.get("PYTHONPATH", "")]),
                 PYTHONIOENCODING="utf-8", PYTHONUTF8="1"),
        cwd=root,
    )
    output = run.stdout + run.stderr
    assert re.search(r"^5 failed in ", run.stdout, re.MULTILINE), output  # 五个用例都是失败，不是报错
    for expected in ("AssertionError: 生产代码把 RuntimeError 留给了用例",
                     "AssertionError: 生产代码把 SystemExit 留给了用例",
                     "AssertionError: 生产代码把 JSONDecodeError 留给了用例",
                     "夹具中的契约失败",
                     "KeyError: '测试自己的错误'"):
        assert expected in output, output
    assert "生产代码把 KeyError" not in output, output
    assert "夹具失败后用例不应执行" not in output, output
    assert "ERROR at setup" not in output, output


def test_skipped_and_xfailed_tests_stay_that_way_without_a_teardown_complaint(tmp_path):
    """用例或夹具里的 pytest.skip() 和 xfail 是 pytest 自己的控制流：运行器仍看到跳过与预期失败，
    插件的钩子包装器不在拆除段里把这个异常再抛一遍——pluggy 对此只发出
    PluggyTeardownRaisedWarning，把警告当错误的运行环境里就成了报错。公开克隆里没有 .venv，
    入口检查的用例按设计跳过，这条路径每次都会走到。"""
    root = tmp_path / "skipped"
    root.mkdir()
    (root / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    demo = root / "test_demo.py"
    demo.write_text(
        "import pytest\n"
        "from contracts import call\n"
        "def one():\n"
        "    return 1\n"
        "def test_skipped_in_the_test():\n"
        "    pytest.skip('没有这份数据')\n"
        "@pytest.fixture\n"
        "def missing():\n"
        "    pytest.skip('夹具里跳过')\n"
        "def test_skipped_in_a_fixture(missing):\n"
        "    assert False, '跳过后用例不应执行'\n"
        "@pytest.mark.xfail\n"
        "def test_expected_failure():\n"
        "    assert call(one) == 2\n"
        "def test_passed():\n"
        "    assert call(one) == 1\n",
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
    assert run.returncode == 0, output
    assert re.search(r"^1 passed, 2 skipped, 1 xfailed(, \d+ warnings?)? in ", run.stdout, re.MULTILINE), output
    assert "跳过后用例不应执行" not in output, output
    assert "PluggyTeardownRaisedWarning" not in output, output


def test_a_child_started_for_a_test_keeps_utf8_output_whatever_the_environment_says(monkeypatch):
    """隔离变异运行器以 -I 启动测试进程，环境里的 PYTHONUTF8、PYTHONIOENCODING 对它不生效，它按系统
    代码页解码；子进程的输出模式于是由 child_environment() 固定给出，调用方按 UTF-8 解码（见下面两条）。
    显式覆盖仍然优先：严格 GBK 标准输出的用例靠它。"""
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.setenv("PYTHONIOENCODING", "gbk")
    environment = contracts.child_environment()
    assert (environment["PYTHONUTF8"], environment["PYTHONIOENCODING"]) == ("1", "utf-8")
    environment = contracts.child_environment(PYTHONUTF8="0", PYTHONIOENCODING="gbk:strict")
    assert (environment["PYTHONUTF8"], environment["PYTHONIOENCODING"]) == ("0", "gbk:strict")


def test_child_output_stays_text_when_some_bytes_cannot_be_decoded(monkeypatch):
    """约定：子进程固定用 UTF-8 输出，测试按 UTF-8 解码、无法解码的字节替换。不写 errors= 时，
    subprocess 的读取线程遇到这样的字节抛 UnicodeDecodeError，stdout 和 stderr 成了 None；把
    proc.stderr[-800:] 写在断言消息里的用例于是报 TypeError，运行器把它记成基础设施错误，
    一次检出也就丢了（2026-12-10 归属引擎第 220 行的变异体）。"""
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.setenv("PYTHONIOENCODING", "gbk")
    code = ("import sys; sys.stdout.write('结果 '); sys.stdout.flush(); sys.stdout.buffer.write(b'\\xff\\n'); "
            "sys.stderr.buffer.write(b'\\xff\\n'); raise SystemExit(3)")
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         encoding="utf-8", errors="replace", env=contracts.child_environment(), timeout=120)
    assert run.returncode == 3
    assert run.stdout == "结果 \ufffd\n", "无法解码的字节被替换，其余文字原样保留"
    assert run.stderr == "\ufffd\n"


def _means_text(value):
    """关键字参数的值是否要求按文本解码：text=True、universal_newlines=True、encoding=某编码。"""
    return not (isinstance(value, ast.Constant) and (value.value is None or value.value is False))


def text_pipes_without_error_handling(path):
    """path 里按文本读取子进程输出、却没有说明遇到无法解码的字节怎么办的调用，返回行号。"""
    lines = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"run", "Popen", "check_output", "call", "check_call"}
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "subprocess"):
            continue
        keywords = {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg}
        decoding = [keywords[name] for name in ("text", "universal_newlines", "encoding") if name in keywords]
        if not any(_means_text(value) for value in decoding):
            continue
        errors = keywords.get("errors")
        if errors is None or (isinstance(errors, ast.Constant) and errors.value == "strict"):
            lines.append(node.lineno)
    return lines


def test_every_text_pipe_in_the_test_suite_says_what_to_do_with_undecodable_bytes():
    """守住上面这条约定：测试代码里新增的子进程调用只要按文本解码，就要同时写 errors=（不是 "strict"）。"""
    offenders = {}
    for path in sorted(TESTS.glob("*.py")):
        for line in text_pipes_without_error_handling(path):
            offenders[f"{path.name}:{line}"] = None
    assert not offenders, "按文本读取子进程输出的调用要同时写 errors=…：" + "、".join(offenders)
