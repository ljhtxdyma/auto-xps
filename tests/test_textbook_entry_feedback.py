"""化学态归属入口在知识库缺失/损坏时的可见反馈（公开克隆场景）。

公开源码分发不含私有教材知识库。此前 ``TextbookKB.load()`` 的
``FileNotFoundError`` 在 Qt 槽内静默消失，用户视角为"点了没反应"。
本文件只 mock 加载器与归属引擎，不依赖私有知识库，可在公开 CI 运行。

变异测试约定：仓库质量门只把 ``AssertionError`` 计为击杀，其他异常
会被判为基础设施错误并中止整轮，故入口调用经 ``_click`` 辅助收敛。
"""
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from autoxps.core.model import XPSRegion
from autoxps.gui.main_window import MainWindow
from autoxps.knowledge.textbook import TextbookKB
from contracts import call


@pytest.fixture
def win(qapp=None):
    app = QApplication.instance() or QApplication([])
    window = call(MainWindow)
    be = np.linspace(280, 292, 60)
    window._regions = [call(XPSRegion, name="C1s", be=be,
                                 counts=np.exp(-((be - 285) / 1) ** 2) * 100 + 3)]
    window._current_region = window._regions[0]
    yield window
    window.close()


def _click(window):
    try:
        window._on_textbook_clicked()
    except Exception as exc:  # noqa: BLE001 —— 测试辅助：任何失败都转断言
        assert False, f"入口调用抛出 {type(exc).__name__}: {exc}"


def _raise(exc):
    def load(cls, path=None):
        raise exc
    return classmethod(load)


def test_missing_knowledge_base_gives_visible_feedback(win, monkeypatch):
    monkeypatch.setattr(TextbookKB, "load", _raise(FileNotFoundError(2, "No such file", "元素XPS知识库.md")))
    _click(win)
    message = win.statusBar().currentMessage()
    assert "不可用" in message and "知识库" in message and "元素XPS知识库.md" in message
    # 必须说明其余功能不受影响，且不产生归属表
    assert "不受影响" in message
    assert win._identify is None


def test_corrupt_knowledge_base_gives_visible_feedback(win, monkeypatch):
    monkeypatch.setattr(TextbookKB, "load", _raise(ValueError("bad table row")))
    _click(win)
    assert "无法解析" in win.statusBar().currentMessage()
    assert "bad table row" in win.statusBar().currentMessage()


def test_undecodable_knowledge_base_gives_visible_feedback(win, monkeypatch):
    monkeypatch.setattr(TextbookKB, "load", _raise(UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")))
    _click(win)
    message = win.statusBar().currentMessage()
    assert "无法解析" in message and "invalid start byte" in message
    assert win._identify is None


def test_missing_knowledge_base_is_logged_not_only_statusbar(win, monkeypatch):
    """双通道：日志页也必须留下记录（状态栏会被后续消息覆盖）。"""
    monkeypatch.setattr(TextbookKB, "load", _raise(FileNotFoundError(2, "No such file", "元素XPS知识库.md")))
    _click(win)
    assert "[不可用]" in win._log.toPlainText()


def test_without_regions_still_prompts_first(win, monkeypatch):
    monkeypatch.setattr(TextbookKB, "load", _raise(FileNotFoundError(2, "No such file", "x.md")))
    win._regions = []
    win._current_region = None
    _click(win)
    assert "先打开数据" in win.statusBar().currentMessage()


def test_loaded_knowledge_base_is_handed_to_identify_all(win, monkeypatch):
    """知识库可用时必须原样交给归属引擎并继续——而不是在入口处提前返回。

    这是把加载拆成 ``_load_textbook_kb`` 之后的正向路径回归。
    """
    import autoxps.identify.engine as engine

    kb = object()  # 归属引擎已替换，只需验证"就是这一份"
    monkeypatch.setattr(TextbookKB, "load", classmethod(lambda cls, path=None: kb))
    seen = {}

    def fake_identify_all(regions, loaded, manual_shifts=None):
        seen.update(kb=loaded, regions=len(regions), shifts=manual_shifts)
        return []

    monkeypatch.setattr(engine, "identify_all", fake_identify_all)
    _click(win)
    assert seen.get("kb") is kb, "加载到的知识库必须传给 identify_all"
    assert seen.get("regions") == 1
    # 没有归属结果时沿用既有提示，且不出现"不可用"
    assert "未找到可归属的元素区域" in win.statusBar().currentMessage()
    assert "不可用" not in win.statusBar().currentMessage()
