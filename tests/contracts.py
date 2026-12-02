"""契约包装：把"不应抛异常""必须抛异常"写成变异运行器认可的断言证据。

运行器（quality/mutation.py）只把用例调用阶段的 AssertionError 算作检出，其他异常一律按
基础设施错误中止整个运行。被测函数意外抛异常时，直接调用的写法只会让用例"报错"，
既不算检出，又打断官方入口。

    result = call(refine, region, library)       # 契约：不抛异常
    raises(ValueError, refine, flat, library)    # 契约：抛出 ValueError，可加 match=…
    require(len(win._regions) == 2, "两条谱都应进入工作区")   # 契约：动作生效

夹具（setup 阶段）里的断言失败不被计数，所以那里的失败先记录下来，文件末尾的 pytest
钩子（由 conftest 注册为本插件的普通钩子）在用例调用阶段开始时以 AssertionError 报出。
夹具里的第一次契约失败就中止这个夹具：随后的代码不再执行，也就不会拿失败调用的结果去
运算而在夹具阶段抛出别的异常。夹具的返回值是一个占位值，依赖它的夹具和后续用例对它的
任何使用（取属性、下标、调用、迭代、长度、with）同样是断言失败。
"""
from __future__ import annotations

import re
import threading

import pytest

_lock = threading.Lock()
_phase = "setup"
_setup_failures: list[str] = []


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


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    enter_phase("setup")


@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef, request):
    """pytest 自己的夹具实现照常运行。夹具被契约失败中止时，把中止换成占位值并照常登记缓存，
    夹具机制（缓存、依赖、拆除）按“成功”对待；用例在调用阶段开始时才以断言报出，运行器才计为
    检出。"""
    outcome = yield
    try:
        outcome.get_result()
    except _FixtureAbort as abort:
        placeholder = _Unavailable(abort.message)
        fixturedef.cached_result = (placeholder, fixturedef.cache_key(request), None)
        outcome.force_result(placeholder)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item):
    """夹具阶段的契约失败在调用阶段以 AssertionError 报出，才算变异检出。"""
    enter_phase("call")
    report_setup_contracts()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_teardown(item, nextitem):
    enter_phase("teardown")
