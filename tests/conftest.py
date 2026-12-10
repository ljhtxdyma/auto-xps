"""pytest 全局夹具。

导入顺序：torch/pandas/lmfit 必须先于 PySide6（见 autoxps/_prelude.py）；
离屏渲染便于无显示环境。
"""
import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import autoxps._prelude  # noqa: F401,E402

# 契约包装的阶段钩子（夹具阶段的契约失败延后到调用阶段报出），见 contracts.py。
pytest_plugins = ["contracts"]

_threads = []  # 本例启动、尚未停稳的分析线程
_owners = []  # 它们的父窗口：窗口析构会连带析构子线程，线程停稳之前保持引用


def stop_started_threads():
    """停掉测试启动后仍在运行的分析线程。

    析构运行中的 QThread 是 Qt 的致命错误，会直接中止整个进程：用例或夹具失败时遗留的线程，
    于是把运行器本该计为检出的一次失败变成“子进程没有留下证据”。
    """
    from shiboken6 import isValid
    for thread in _threads:
        if isValid(thread) and thread.isRunning():
            thread.requestInterruption()
            if not thread.wait(60000):
                thread.terminate()
                thread.wait(5000)
    _threads.clear()
    _owners.clear()


@pytest.fixture(scope="session", autouse=True)
def analysis_threads_do_not_outlive_their_test():
    """记下测试启动的每个分析线程和它的父窗口。每例的拆除阶段先于夹具收尾运行，那时窗口
    还在；线程停稳之后才解除引用，窗口和线程才被析构。"""
    from autoxps.gui.workers import AnalysisWorker
    original = AnalysisWorker.start

    def recording_start(self, *args, **kwargs):
        _threads.append(self)
        if self.parent() is not None:
            _owners.append(self.parent())
        return original(self, *args, **kwargs)

    AnalysisWorker.start = recording_start
    yield
    stop_started_threads()
    AnalysisWorker.start = original


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_teardown(item, nextitem):
    stop_started_threads()


@pytest.fixture(autouse=True)
def isolated_settings_file(tmp_path, monkeypatch):
    """每例用真实独立 INI；继承环境的入口子进程也不接触用户设置。"""
    path = tmp_path / "gui-settings.ini"
    monkeypatch.setenv("AUTOXPS_SETTINGS_FILE", str(path.resolve()))
    return path


@pytest.fixture
def preserved_entry_globals():
    """入口与异常钩子测试结束后恢复调用前的全局反馈通道。"""
    from autoxps import __main__ as entry

    previous_hook, previous_window = sys.excepthook, entry._WINDOW_REF
    try:
        yield
    finally:
        sys.excepthook = previous_hook
        entry._WINDOW_REF = previous_window
