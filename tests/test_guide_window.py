"""“帮助 → 使用指南”：窗口读的是随程序分发的文档，链接只在文档集合内跳转，外部链接交给系统浏览器。"""
from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QUrl

from contracts import call, require

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def repository(monkeypatch):
    """指南窗口从应用根目录找文档；测试一律指向本文件所在的目录，那里的文档在源码树、公开克隆和
    wheel 的验证布局里都在（wheel 安装本身不带文档，此时窗口按“没有随当前安装分发”处理）。"""
    from autoxps.gui import guide

    monkeypatch.setattr(guide.paths, "app_root", lambda: ROOT)


@pytest.fixture
def message_box(monkeypatch):
    """文档缺失时主窗口弹模态提示框；离屏测试里换成记录器（记下标题和正文），免得卡在对话框里。"""
    from PySide6.QtWidgets import QMessageBox

    shown = []
    monkeypatch.setattr(QMessageBox, "information",
                        lambda *args: shown.append(args[1:3]) or QMessageBox.StandardButton.Ok)
    return shown


def test_guide_window_shows_the_user_guide_and_follows_relative_links(qapp, repository):
    from autoxps.gui.guide import GuideWindow

    window = call(GuideWindow)
    try:
        require(call(window.load), "使用指南应随源码一起存在")
        require(call(call(getattr, window, "windowTitle")) == "使用指南", "窗口标题应是“使用指南”")
        text = call(window.toPlainText)
        require("一次完整的分析" in text and "结果的边界" in text, "窗口里应是使用指南的正文")
        call(window.open_link, QUrl("formats.md"))
        require("XPS 输入格式与边界" in call(window.toPlainText), "相对链接应在窗口内打开目标文档")
        call(window.open_link, QUrl("../fit-diagnostics.md"))
        require("诊断" in call(window.toPlainText), "上一级目录里的相对链接也应能打开")
        call(window.load)
        require("一次完整的分析" in call(window.toPlainText), "不带参数时应回到使用指南开头")
    finally:
        call(window.close)


def _size_of(widget, method):
    size = call(call(getattr, widget, method))
    return call(call(getattr, size, "width")), call(call(getattr, size, "height"))


def test_guide_window_opens_at_its_default_size_and_never_shrinks_below_the_readable_minimum(qapp):
    """默认 880×720：首屏放得下使用指南的一整节；最小 520×380：再小正文和表格就读不成句。
    两项在窗口显示之前就已生效，不依赖屏幕大小。"""
    from autoxps.gui.guide import GuideWindow

    window = call(GuideWindow)
    try:
        require(_size_of(window, "size") == (880, 720), "指南窗口的默认尺寸应是 880×720")
        require(_size_of(window, "minimumSize") == (520, 380), "指南窗口的最小尺寸应是 520×380")
        call(window.resize, 200, 100)
        require(_size_of(window, "size") == (520, 380), "窗口缩小到最小尺寸以下时应停在 520×380")
    finally:
        call(window.close)


def test_external_links_go_to_the_system_browser_and_nothing_else_is_opened(qapp, monkeypatch, repository):
    from autoxps.gui import guide

    opened = []
    monkeypatch.setattr(guide.QDesktopServices, "openUrl", opened.append)
    window = call(guide.GuideWindow)
    try:
        require(call(window.load), "使用指南应随源码一起存在")
        before = call(window.toPlainText)
        for target in ("https://example.org/paper", "mailto:someone@example.org",
                       "file:///C:/Windows/win.ini", "javascript:alert(1)", "ftp://example.org/x"):
            call(window.open_link, QUrl(target))
        require([call(call(getattr, url, "toString")) for url in opened]
                == ["https://example.org/paper", "mailto:someone@example.org"],
                "只把 http、https 和邮件链接交给系统浏览器")
        require(call(window.toPlainText) == before, "外部链接不改变窗口内容")
    finally:
        call(window.close)


def test_links_beyond_the_application_root_and_missing_files_are_not_read(qapp, monkeypatch, tmp_path):
    from autoxps.gui import guide

    docs = tmp_path / "root" / "docs" / "public"
    docs.mkdir(parents=True)
    (docs / "user-guide.md").write_text("# 指南\n\n正文\n", encoding="utf-8")
    (tmp_path / "root" / "docs" / "linked.md").write_text("# 应用根目录内的文档\n", encoding="utf-8")
    (tmp_path / "outside.md").write_text("# 应用根目录之外的文件\n", encoding="utf-8")  # 从指南目录上溯三层
    monkeypatch.setattr(guide.paths, "app_root", lambda: tmp_path / "root")
    window = call(guide.GuideWindow)
    try:
        require(call(window.load), "临时目录里的指南应能读出来")
        call(window.open_link, QUrl("../../outside.md"))
        require("指南" in call(window.toPlainText), "越过应用根目录的链接不应被读取")
        call(window.open_link, QUrl("../absent.md"))
        require("指南" in call(window.toPlainText), "链接指向的文件不存在时保持当前文档")
        call(window.open_link, QUrl("../linked.md"))
        require("应用根目录内的文档" in call(window.toPlainText), "根目录内存在的相对链接应能打开")
    finally:
        call(window.close)


def test_document_absent_from_the_installation_is_reported_by_name(qapp, monkeypatch, tmp_path):
    from autoxps.gui import guide

    monkeypatch.setattr(guide.paths, "app_root", lambda: tmp_path)
    window = call(guide.GuideWindow)
    try:
        require(call(window.load) is False, "文档没有随安装分发时应返回 False")
        text = call(window.toPlainText)
        require("没有随当前安装分发" in text and "docs/public/user-guide.md" in text, "应写明缺的是哪份文档")
        require(call(window.load, "docs/public/absent.md") is False, "缺失的文档同样返回 False")
        require("docs/public/absent.md" in call(window.toPlainText), "应写明这次缺的文档")
        call(window.open_link, QUrl("absent.md"))
        require("docs/public/absent.md" in call(window.toPlainText), "加载失败后相对链接不去读别的文件")
    finally:
        call(window.close)


def _guide_action(win):
    from PySide6.QtGui import QAction

    actions = [action for action in call(win.findChildren, QAction) if call(call(getattr, action, "text")) == "使用指南"]
    require(len(actions) == 1, "帮助菜单里应有一个“使用指南”")
    return actions[0]


def test_help_menu_opens_one_guide_window_and_keeps_it(qapp, repository, message_box):
    from autoxps.gui.guide import GuideWindow
    from autoxps.gui.main_window import MainWindow

    win = call(MainWindow)
    try:
        action = _guide_action(win)
        shortcut = call(call(getattr, action, "shortcut"))
        require(call(call(getattr, shortcut, "toString")) == "F1", "使用指南的快捷键应是 F1")
        call(call(getattr, action, "trigger"))
        guide = call(win.findChild, GuideWindow)
        require(guide is not None, "点“使用指南”应打开指南窗口")
        require(call(call(getattr, guide, "isVisible")), "指南窗口应显示出来")
        require("一次完整的分析" in call(call(getattr, guide, "toPlainText")), "指南窗口里应是使用指南")
        call(call(getattr, action, "trigger"))
        require(call(win.findChild, GuideWindow) is guide, "再次点击应沿用同一个窗口")
        call(call(getattr, guide, "close"))
        require(not call(call(getattr, guide, "isVisible")), "关闭只是隐藏窗口")
        call(call(getattr, action, "trigger"))
        require(call(call(getattr, guide, "isVisible")), "再点“使用指南”应重新显示")
        require(message_box == [], "文档齐全时不应弹出缺失提示")
    finally:
        call(win.close)


def test_help_menu_names_a_guide_that_is_not_shipped_instead_of_showing_an_empty_window(qapp, monkeypatch, tmp_path,
                                                                                       message_box):
    from autoxps.gui import guide
    from autoxps.gui.guide import GuideWindow
    from autoxps.gui.main_window import MainWindow

    monkeypatch.setattr(guide.paths, "app_root", lambda: tmp_path)
    win = call(MainWindow)
    try:
        call(call(getattr, _guide_action(win), "trigger"))
        window = call(win.findChild, GuideWindow)
        require(window is not None and not call(call(getattr, window, "isVisible")),
                "文档没有随安装分发时不显示空的指南窗口")
        require(len(message_box) == 1 and message_box[0][0] == "使用指南", "应弹出一个标题为“使用指南”的提示框")
        require("没有随当前安装分发" in message_box[0][1] and "docs/public/user-guide.md" in message_box[0][1],
                "提示框应写明缺的是哪份文档")
    finally:
        call(win.close)
