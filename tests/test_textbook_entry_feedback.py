"""化学态归属入口在知识库缺失/损坏时的可见反馈（公开克隆场景）。

公开源码分发不含私有教材知识库。此前 ``TextbookKB.load()`` 的
``FileNotFoundError`` 在 Qt 槽内静默消失，用户视角为"点了没反应"。
此测试只 mock 加载器，不依赖私有知识库，可在公开 CI 运行。
"""
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from autoxps.core.model import XPSRegion
from autoxps.gui.main_window import MainWindow
from autoxps.knowledge.textbook import TextbookKB


@pytest.fixture
def win(qapp=None):
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    be = np.linspace(280, 292, 60)
    window._regions = [XPSRegion(name="C1s", be=be,
                                 counts=np.exp(-((be - 285) / 1) ** 2) * 100 + 3)]
    window._current_region = window._regions[0]
    yield window
    window.close()


def _raise(exc):
    def load(cls, path=None):
        raise exc
    return classmethod(load)


def test_missing_knowledge_base_gives_visible_feedback(win, monkeypatch):
    monkeypatch.setattr(TextbookKB, "load", _raise(FileNotFoundError(2, "No such file", "元素XPS知识库.md")))
    win._on_textbook_clicked()
    message = win.statusBar().currentMessage()
    assert "不可用" in message and "知识库" in message and "元素XPS知识库.md" in message
    # 必须说明其余功能不受影响，且不产生归属表
    assert "不受影响" in message
    assert win._identify is None


def test_corrupt_knowledge_base_gives_visible_feedback(win, monkeypatch):
    monkeypatch.setattr(TextbookKB, "load", _raise(ValueError("bad table row")))
    win._on_textbook_clicked()
    assert "无法解析" in win.statusBar().currentMessage()
    assert "bad table row" in win.statusBar().currentMessage()


def test_missing_knowledge_base_is_logged_not_only_statusbar(win, monkeypatch):
    """双通道：日志页也必须留下记录（状态栏会被后续消息覆盖）。"""
    monkeypatch.setattr(TextbookKB, "load", _raise(FileNotFoundError(2, "No such file", "元素XPS知识库.md")))
    win._on_textbook_clicked()
    assert "[不可用]" in win._log.toPlainText()


def test_without_regions_still_prompts_first(win, monkeypatch):
    monkeypatch.setattr(TextbookKB, "load", _raise(FileNotFoundError(2, "No such file", "x.md")))
    win._regions = []
    win._current_region = None
    win._on_textbook_clicked()
    assert "先打开数据" in win.statusBar().currentMessage()
