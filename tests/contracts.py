"""契约包装：把"不应抛异常""必须抛异常"写成变异运行器认可的断言证据。

运行器（quality/mutation.py）只把用例调用阶段的 AssertionError 算作检出，其他异常一律按
基础设施错误中止整个运行。被测函数意外抛异常时，直接调用的写法只会让用例"报错"，
既不算检出，又打断官方入口。

    result = call(refine, region, library)       # 契约：不抛异常
    raises(ValueError, refine, flat, library)    # 契约：抛出 ValueError，可加 match=…
    require(len(win._regions) == 2, "两条谱都应进入工作区")   # 契约：动作生效

夹具（setup 阶段）里的断言失败不被计数，所以那里的失败先记录下来，文件末尾的 pytest
钩子（由 conftest 注册为本插件的普通钩子）在用例调用阶段开始时以 AssertionError 报出。
call 在夹具中失败后返回一个占位值：作用域夹具会把它原样缓存并交给后续用例，那里对它的
任何使用（取属性、下标、调用、迭代、长度、with）同样是断言失败，而不是对 None 取属性的
AttributeError。夹具随后的代码不能再依赖这次调用的结果。
"""
from __future__ import annotations

import re
import threading

import pytest

_lock = threading.Lock()
_phase = "setup"
_setup_failures: list[str] = []


class _Unavailable:
    """call()/require() 在夹具阶段失败后的占位返回值；见模块说明。"""

    def __init__(self, message: str) -> None:
        self._message = message

    def _refuse(self, *args, **kwargs):
        return _fail(self._message)

    def _refuse_iter(self, *args, **kwargs):
        _fail(self._message)  # 夹具阶段只记录；调用阶段在这里抛出
        return iter(())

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
        in_call = _phase == "call"
        if not in_call:
            _setup_failures.append(message)
    if in_call:
        raise AssertionError(message) from cause
    return _Unavailable(message)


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


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item):
    """夹具阶段的契约失败在调用阶段以 AssertionError 报出，才算变异检出。"""
    enter_phase("call")
    report_setup_contracts()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_teardown(item, nextitem):
    enter_phase("teardown")
