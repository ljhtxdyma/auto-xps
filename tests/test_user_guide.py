"""使用指南点名的文字必须与程序一致：按钮、菜单、状态、日志或判定改了名，指南要跟着改。"""
from __future__ import annotations

import re
from operator import getitem
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autoxps.core.results import RAW_REFERENCE_BASIS
from autoxps.gui.navigation import _analysis_status
from contracts import call, require

GUIDE = Path(__file__).parents[1] / "docs" / "public" / "user-guide.md"


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def text_of(obj):
    """一个 Qt 对象的文字（经契约取属性再调用）。"""
    return call(call(getattr, obj, "text"))


def texts(objects):
    """Qt 对象的文字：去掉快捷键标记 & 和菜单标题里的 (F) 这类助记符，空文字略去。"""
    rows = []
    for obj in objects:
        value = text_of(obj)
        if value:
            rows.append(call(re.sub, r"\(&.\)|&", "", value))
    return rows


def status(result):
    row = call(_analysis_status, result)
    require(len(row) == 2, "分析状态应是文字和颜色两项")
    return call(getitem, row, 0)


def test_user_guide_names_the_labels_the_window_actually_shows(qapp):
    from PySide6.QtWidgets import QPushButton, QToolBar, QToolButton

    from autoxps.gui.main_window import MainWindow

    guide = call(GUIDE.read_text, encoding="utf-8")
    win = call(MainWindow)
    try:
        top = call(call(win.menuBar).actions)
        labels = texts(top)
        for action in top:
            menu = call(call(getattr, action, "menu"))
            if menu is not None:
                labels += texts(call(menu.actions))
        bars = call(win.findChildren, QToolBar)
        require(len(bars) == 2, "主窗口应有主工具栏和显示工具栏两条工具栏")
        for bar in bars:
            labels += texts(call(bar.actions))
            labels += texts(call(bar.findChildren, QPushButton)) + texts(call(bar.findChildren, QToolButton))
        buttons = call(getattr, win, "_section_buttons")
        require(isinstance(buttons, dict) and buttons, "谱图下方应有分区按钮")
        labels += texts(list(buttons.values()))
        for name, columns in (("_make_table", 4), ("_identify_table", 6)):
            table = call(call(getattr, win, name))
            items = [call(call(getattr, table, "horizontalHeaderItem"), column) for column in range(columns)]
            require(all(item is not None for item in items), "结果表应有完整的表头")
            labels += texts(items)
        title = call(getattr, call(getattr, win, "_navigation"), "_title")
        labels.append(text_of(title))
        phases = ["A", "B"]
        refined = SimpleNamespace(r_squared=.99, phases=phases, fractions=np.array([.5, .5]),
                                  fraction_basis=RAW_REFERENCE_BASIS)
        done = {"refined": refined, "fractions": np.array([.5, .5]), "phases": phases}
        labels += [status(None), status({"refined": None}), status(done),
                   status(dict(done, refined=SimpleNamespace(**dict(vars(refined), r_squared=.9))))]
    finally:
        call(win.close)
    missing = [label for label in dict.fromkeys(labels) if label not in guide]
    assert missing == []


def test_user_guide_quotes_the_words_the_log_and_the_rules_use():
    import autoxps
    from autoxps.core.importers.reporting import ImportIssue, ImportResult

    guide = call(GUIDE.read_text, encoding="utf-8")
    package = call(Path, call(getattr, autoxps, "__file__")).parent
    quoted = {
        "gui/main_window.py": ("[跳过]", "无相定量模型"),
        "identify/engine.py": ("高可信", "可信", "存疑", "不符", "否决(", "证据不足（需补测或复核：",
                               "荷电未校准", "主峰与噪声不可分", "无可用窄扫峰"),
    }
    missing = []
    for relative, words in quoted.items():
        source = call((package / relative).read_text, encoding="utf-8")
        missing += [f"{relative}: {word}" for word in words if word not in source or word not in guide]
    result = call(ImportResult, [None] * 3, imported_files=["a", "b"],
                  issues=[ImportIssue("x", "code", "error", "bad"), ImportIssue("y", "code", "info", "skipped"),
                          ImportIssue("z", "code", "warning", "note")])
    summary = call(result.summary)
    assert summary == "成功 2 文件 / 3 条谱；失败 1；跳过 1；提示 1", f"导入摘要的写法变了，指南要跟着改：{summary}"
    assert "成功 N 文件 / M 条谱；失败 …；跳过 …；提示 …" in guide, "指南引用的导入摘要应与程序写法一致"
    assert missing == []
