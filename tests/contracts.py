"""契约包装：把"不应抛异常""必须抛异常"写成变异运行器认可的断言证据。

运行器（quality/mutation.py）只把用例调用阶段的 AssertionError 算作检出，其他异常一律按
基础设施错误中止整个运行。被测函数意外抛异常时，直接调用的写法只会让用例"报错"，
既不算检出，又打断官方入口。

    result = call(refine, region, library)       # 契约：不抛异常
    raises(ValueError, refine, flat, library)    # 契约：抛出 ValueError，可加 match=…
    require(len(win._regions) == 2, "两条谱都应进入工作区")   # 契约：动作生效
    subprocess.run([sys.executable, "-m", "autoxps.cli"], env=child_environment())  # 子进程跑同一份源码

夹具（setup 阶段）里的断言失败不被计数，所以那里的失败先记录下来，文件末尾的 pytest
钩子（由 conftest 注册为本插件的普通钩子）在用例调用阶段开始时以 AssertionError 报出。
夹具里的第一次契约失败就中止这个夹具：随后的代码不再执行，也就不会拿失败调用的结果去
运算而在夹具阶段抛出别的异常。夹具的返回值是一个占位值，依赖它的夹具和后续用例对它的
任何使用（取属性、下标、调用、迭代、长度、with）同样是断言失败。

契约让意图明确、消息准确，是测试该有的写法。此外有一条兜底规则，免得一处漏写就中止整轮
变异：异常的回溯里只要途经了生产代码（项目内、tests/ 之外的帧），就按同一条契约处理——
调用阶段是断言失败，夹具阶段中止该夹具并交给用例占位值。判断时跳过标准库和第三方库的帧：
库抛出的异常算不算，取决于调用它的是生产代码还是测试代码。回溯只在测试代码里的异常
（例如直接对长度不对的结果做运算）仍然是错误，运行器照旧按基础设施错误处理，这类测试
应先断言结果的形状。
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
import threading
import traceback
from pathlib import Path

import pytest
from _pytest.outcomes import OutcomeException

_lock = threading.Lock()
_phase = "setup"
_setup_failures: list[str] = []

_TESTS = Path(os.path.normcase(str(Path(__file__).resolve().parent)))
_PROJECT = _TESTS.parent
_STDLIB = tuple(Path(os.path.normcase(str(root))) for root in (sys.base_prefix, sys.base_exec_prefix))
_LIBRARY_DIRS = {"site-packages", "dist-packages"}
_PRODUCTION_PACKAGES = ("autoxps", "autoxps_vamas")
_production_roots: tuple[Path, ...] | None = None


def _package_roots() -> tuple[Path, ...]:
    """被测包实际所在的位置：源码树、公开克隆的导出目录，或安装后的 site-packages。
    第一次用到时才解析：那时 sys.path 和已导入的模块都已就绪。"""
    global _production_roots
    if _production_roots is None:
        roots = []
        for name in _PRODUCTION_PACKAGES:
            module = sys.modules.get(name)
            try:
                spec = module.__spec__ if module is not None else importlib.util.find_spec(name)
            except (ModuleNotFoundError, ValueError):
                spec = None
            for location in getattr(spec, "submodule_search_locations", None) or ():
                roots.append(Path(os.path.normcase(str(Path(location).resolve()))))
        _production_roots = tuple(roots)
    return _production_roots


class _FixtureAbort(BaseException):
    """夹具阶段的契约失败：中止所在夹具，由 pytest_fixture_setup 钩子接住。

    不是 Exception 的子类，夹具或被测代码里的 ``except Exception`` 不会把它吞掉。"""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class _Unavailable:
    """夹具被中止后交给用例的占位值；见模块说明。"""

    def __init__(self, message: str) -> None:
        self._message = message

    def _refuse(self, *args, **kwargs):
        return _fail(self._message)

    def _refuse_iter(self, *args, **kwargs):
        _fail(self._message)
        return iter(())  # 只有收集和拆除阶段会走到这里

    def _refuse_len(self, *args, **kwargs):
        _fail(self._message)
        return 0

    def _refuse_exit(self, *args, **kwargs):
        self._refuse()
        return False  # 不吞掉 with 块里的异常

    __getattr__ = __getitem__ = __call__ = __enter__ = _refuse
    __iter__ = _refuse_iter
    __len__ = _refuse_len
    __exit__ = _refuse_exit

    def __repr__(self) -> str:
        return f"<夹具中的契约失败: {self._message}>"


def enter_phase(phase: str) -> None:
    """pytest 钩子在用例的每个阶段开始时调用。"""
    global _phase
    with _lock:
        _phase = phase
        if phase == "setup":
            _setup_failures.clear()


def report_setup_contracts() -> None:
    """调用阶段开始时调用：夹具阶段记录的契约失败在这里成为断言失败。"""
    with _lock:
        failures, _setup_failures[:] = _setup_failures[:], []
    if failures:
        raise AssertionError("夹具中的契约失败：\n" + "\n".join(failures))


def _frame_kind(filename: str) -> str:
    """回溯中的一帧属于谁："library"（标准库和第三方库）、"test"（tests/ 下）、"production"
    （项目内其余位置）或 "other"（项目之外，例如运行器自身）。"""
    if not os.path.isabs(filename):
        return "other"  # 冻结模块等没有源文件位置的帧
    path = Path(os.path.normcase(filename))
    if any(path.is_relative_to(root) for root in _package_roots()):
        return "production"  # 被测包自己的帧先于目录名判断：从 wheel 安装到 site-packages 的 autoxps 仍是生产代码
    if _LIBRARY_DIRS.intersection(path.parts) or any(path.is_relative_to(root) for root in _STDLIB):
        return "library"
    if path.is_relative_to(_TESTS):
        return "test"
    return "production" if path.is_relative_to(_PROJECT) else "other"


def through_production(error: BaseException) -> bool:
    """异常是否途经生产代码：回溯里有项目内、tests/ 之外的帧。"""
    if isinstance(error, MemoryError):
        return False  # 环境问题，不是被测代码的行为
    return any(_frame_kind(frame.f_code.co_filename) == "production"
               for frame, _ in traceback.walk_tb(error.__traceback__))


def _escaped(error: BaseException) -> str:
    return (f"生产代码把 {type(error).__name__} 留给了用例，这里没有约定它的契约：{error}\n"
            "不应抛异常的调用写成 call(...)，应抛出的写成 raises(类型, ...)")


def _label(function) -> str:
    name = getattr(function, "__name__", None)
    return name or getattr(type(function), "__name__", repr(function))


def _fail(message: str, cause: BaseException | None = None):
    with _lock:
        phase = _phase
        if phase != "call":
            _setup_failures.append(message)
    if phase == "call":
        raise AssertionError(message) from cause
    if phase == "setup":
        raise _FixtureAbort(message) from cause
    return _Unavailable(message)  # 收集和拆除阶段：只记录


def require(condition, message: str):
    """契约：condition 必须成立。界面动作多把失败转成状态栏提示而不抛异常，
    夹具和用例据此断言动作的效果（如导入后工作区的谱数）。"""
    if not condition:
        return _fail(message)
    return True


def call(function, *args, **kwargs):
    """契约：function 对这些输入不应抛异常；抛出即断言失败。"""
    try:
        return function(*args, **kwargs)
    except SystemExit as error:
        return _fail(f"{_label(function)} 不应退出程序，实际 SystemExit: {error.code}", error)
    except Exception as error:
        return _fail(f"{_label(function)} 不应抛异常，实际抛出 {type(error).__name__}: {error}", error)


def raises(expected, function, *args, match=None, **kwargs):
    """契约：function 抛出 expected（可按 match 限定消息）；成功时返回该异常。"""
    label = f"{_label(function)} 应抛 {expected.__name__}"
    try:
        function(*args, **kwargs)
    except expected as error:
        if match is not None and re.search(match, str(error)) is None:
            return _fail(f"{label}，消息 {str(error)!r} 不匹配 {match!r}", error)
        return error
    except SystemExit as error:
        return _fail(f"{label}，实际退出 SystemExit: {error.code}", error)
    except Exception as error:
        return _fail(f"{label}，实际抛出 {type(error).__name__}: {error}", error)
    return _fail(f"{label}，实际未抛异常")


def child_environment(**overrides) -> dict:
    """启动 Python 子进程用的环境变量：当前环境，加上 PYTHONPATH——本进程实际导入的 autoxps 源码目录
    在最前——最后用 overrides 覆盖。隔离变异运行器只把它那份快照的源码放进本进程的 sys.path，
    子进程拿不到；不传的话子进程通过可编辑安装导入工作区里的源码，对变异体视而不见
    （没做可编辑安装的环境里则直接导入失败）。

    子进程固定用 UTF-8 输出（PYTHONUTF8、PYTHONIOENCODING），调用方按 UTF-8 解码并写
    errors="replace"（见 test_contracts.py）：隔离变异运行器以 -I 启动本进程，本进程不认环境里的
    这两个变量、按系统代码页解码，不固定的话子进程的输出就可能解不开。"""
    import autoxps  # 延后导入：契约模块也在没有安装 autoxps 的演示项目里使用
    source = str(Path(autoxps.__file__).resolve().parents[1])
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join([source, os.environ.get("PYTHONPATH", "")]),
                       PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    environment.update(overrides)
    return environment


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    enter_phase("setup")


def _hand_over_placeholder(fixturedef, request, outcome, message: str, *, recorded: bool) -> None:
    """夹具被中止后：记下失败（recorded 为真时 _fail 已经记过），把夹具的返回值换成占位值并照常
    登记缓存。"""
    if not recorded:
        with _lock:
            _setup_failures.append(message)
    placeholder = _Unavailable(message)
    fixturedef.cached_result = (placeholder, fixturedef.cache_key(request), None)
    outcome.force_result(placeholder)


@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef, request):
    """pytest 自己的夹具实现照常运行。夹具被契约失败中止，或把途经生产代码的异常抛出了夹具
    （pytest 记下它并重新抛出，本来会成为夹具阶段的错误）时，都换成占位值并照常登记缓存，
    夹具机制（缓存、依赖、拆除）按“成功”对待；用例在调用阶段开始时才以断言报出，运行器
    才计为检出。其余异常（测试代码自己的错误、skip、xfail）原样抛出。"""
    outcome = yield
    try:
        outcome.get_result()
    except OutcomeException:
        pass  # skip、xfail：pytest 自己的控制流，已经留在 outcome 里
    except _FixtureAbort as abort:
        _hand_over_placeholder(fixturedef, request, outcome, abort.message, recorded=True)
    except (Exception, SystemExit) as error:
        if through_production(error):
            _hand_over_placeholder(fixturedef, request, outcome, _escaped(error), recorded=False)


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_call(item):
    """用例调用阶段。开始时把夹具阶段记录的契约失败以 AssertionError 报出；用例抛出的异常
    途经了生产代码时换成 AssertionError。两者才算变异检出。

    skip 和 xfail 是 pytest 自己的控制流，已经留在 outcome 里，不在拆除段里再抛一遍。
    替换异常也用 outcome.force_exception，不在拆除段里 raise（pluggy 对旧式钩子包装器
    拆除段里抛出的异常只发出 PluggyTeardownRaisedWarning）。"""
    enter_phase("call")
    report_setup_contracts()
    outcome = yield
    try:
        outcome.get_result()
    except OutcomeException:
        pass  # skip、xfail：pytest 自己的控制流，已经留在 outcome 里
    except (Exception, SystemExit) as error:
        if through_production(error):
            assertion = AssertionError(_escaped(error))
            assertion.__cause__ = error  # 回溯里保留原始异常
            outcome.force_exception(assertion)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_teardown(item, nextitem):
    enter_phase("teardown")
