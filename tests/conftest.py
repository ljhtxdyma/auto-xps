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
