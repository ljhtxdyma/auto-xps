"""工作区可见控件与真实控制器之间的用户操作回归。"""
from operator import getitem

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from autoxps.gui.main_window import MainWindow
from contracts import call, require
from table_views import cell


@pytest.fixture
def window(tmp_path):
    app = QApplication.instance() or QApplication([])
    win = call(MainWindow)
    for name, center in (("Co2p", 780), ("C1s", 285)):
        path = tmp_path / f"{name}.csv"
        np.savetxt(path, [[center-1, 10], [center, 20], [center+1, 10]], delimiter=",")
        call(win.load_file, path)
    require(len(win._regions) == 2, "夹具导入的两条谱应全部进入工作区")  # 失败由 conftest 在调用阶段以断言报出
    yield win
    win._worker = None
    win.close()
    app.processEvents()


def test_sections_remain_reachable_without_long_tab_bar(window):
    win = window
    assert win._tabs.tabBar().isHidden()
    win._navigation.regionSelected.emit(0)
    assert win._current_region is win._regions[0]
    assert "Co2p" in win._region_heading.text()
    win._section_buttons["identify"].click()
    assert win._tabs.tabText(win._tabs.currentIndex()) == "元素归属"
    assert "不是统计概率" in win._result_note.text()
    win._section_buttons["log"].click()
    assert win._tabs.tabText(win._tabs.currentIndex()) == "日志"
    win._section_buttons["results"].click()
    assert win._tabs.currentIndex() == 0
    assert win._section_buttons["results"].isChecked()
    call(win._select_region, -1)
    assert win._tabs.currentIndex() == 0


def test_same_region_selection_exits_overlay(window):
    win = window
    win.canvas.show_overlay(win._regions)
    assert win.canvas._overlay_active
    win._navigation.regionSelected.emit(1)
    assert not win.canvas._overlay_active
    assert win.canvas._raw_item is not None


def test_explicit_batch_button_and_cancel_control(window, monkeypatch):
    win = window
    launches = []
    monkeypatch.setattr(win, "_run_next_batch", lambda: launches.append(list(win._batch_queue)))
    win._analyze_btn.click()  # C1s 当前：不能隐式发起一批任务
    assert not launches
    win._batch_btn.click()
    assert launches == [[win._regions[0]]]
    class Worker:
        interrupted = False
        def requestInterruption(self):
            self.interrupted = True
        def deleteLater(self):
            pass
    worker = Worker()
    win._worker = worker
    call(win._set_busy, True)
    assert not win._analyze_btn.isEnabled() and not win._batch_btn.isEnabled()
    assert win._cancel_btn.isEnabled() and not win._progress.isHidden()
    call(win._on_batch_clicked)
    assert len(launches) == 1
    win._cancel_btn.click()
    assert worker.interrupted and not win._cancel_btn.isEnabled()
    assert not win._batch_queue
    call(win._on_analysis_finished)
    assert win._progress.isHidden() and win._analyze_btn.isEnabled()


def test_empty_workspace_and_no_supported_batch():
    app = QApplication.instance() or QApplication([])
    win = call(MainWindow)
    try:
        call(win._on_batch_clicked)
        assert "没有支持" in win.statusBar().currentMessage()
        call(win._show_section, "results")
        hint = win.canvas._empty_hint.pos()
        assert hint.x() == .5 and hint.y() == .5
        x, y = win.canvas._plot.viewRange()
        assert min(x) <= hint.x() <= max(x) and min(y) <= hint.y() <= max(y)
    finally:
        win.close()
        app.processEvents()


def test_region_change_hides_stale_cursor(window):
    canvas = window.canvas
    call(canvas._set_crosshair_visible, True)
    call(window._select_region, 0)
    assert canvas._cursor_label.isHidden()
    assert not canvas._vline.isVisible()


def test_background_result_preserves_log_context(window):
    call(window._show_section, "log")
    call(window._on_analysis_done, {"phases": ["A"], "fractions": np.array([1.]), "std": np.array([.1])})
    assert "处理记录" in window._result_note.text()
    assert window._section_buttons["log"].isChecked()


def test_processing_record_takes_the_keyboard_focus_so_select_all_reaches_it(window):
    app = QApplication.instance()
    window.show()
    app.processEvents()
    call(window._log_line, "probe line one")
    call(window._log_line, "probe line two")
    button = call(getitem, window._section_buttons, "log")
    button.setFocus()  # 点过按钮之后键盘焦点留在按钮上
    QTest.mouseClick(button, Qt.LeftButton)
    app.processEvents()
    require(window.focusWidget() is window._log,
            "按“处理记录”后键盘焦点应在处理记录上；留在按钮上时 Ctrl+A、Ctrl+C 复制不到任何内容")
    QTest.keyClick(window.focusWidget(), Qt.Key_A, Qt.ControlModifier)
    selected = window._log.textCursor().selectedText().replace("\u2029", "\n")
    assert selected == window._log.toPlainText() and "probe line two" in selected


def test_pressing_the_highlighted_section_button_again_keeps_it_highlighted(window):
    win = window
    win._navigation.regionSelected.emit(0)
    for key, title in (("results", win._tabs.tabText(0)), ("identify", "元素归属"), ("log", "日志")):
        win._section_buttons[key].click()
        win._section_buttons[key].click()  # 再按一次当前分区的按钮：按钮会自己取消勾选，页面并没有变
        assert win._tabs.tabText(win._tabs.currentIndex()) == title
        assert [name for name, button in win._section_buttons.items() if button.isChecked()] == [key]


def test_section_buttons_of_an_empty_workspace_stay_with_the_record():
    app = QApplication.instance() or QApplication([])
    win = call(MainWindow)
    try:
        win._section_buttons["results"].click()  # 没有谱时没有可显示的相分数页，页面不变
        assert win._tabs.tabText(win._tabs.currentIndex()) == "日志"
        assert [name for name, button in win._section_buttons.items() if button.isChecked()] == ["log"]
    finally:
        win.close()
        app.processEvents()


def test_export_cancel_and_failure_preserve_result(window, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QFileDialog
    result = {"phases": ["A"], "fractions": np.array([1.]), "std": np.array([.1])}
    call(window._on_analysis_done, result)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: ("", ""))
    call(window._on_export_clicked)
    assert window._last_analysis is result
    target = tmp_path / "unwritable.xlsx"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(target), ""))
    def denied(path):
        raise PermissionError("文件已被占用")
    monkeypatch.setattr(window, "_export_workbook", denied)
    call(window._on_export_clicked)
    assert "文件已被占用" in window.statusBar().currentMessage()
    assert window._last_analysis is result
    assert not target.exists()


def test_identify_short_source_keeps_full_source_across_restore(window):
    from autoxps.gui.main_window import _identify_cell
    from autoxps.gui.workspace import _restore_identification
    source = r"E:\deep\experiment\sample.vms · Cu2p"
    table = call(window._identify_table)
    require(table is not None, "化学态归属入口应生成归属表")
    table.setRowCount(1)
    table.setItem(0, 0, call(_identify_cell, source, 0))
    assert cell(table, 0, 0).text() == "sample.vms · Cu2p"
    assert cell(table, 0, 0).toolTip() == source
    rows = call(window._identify_rows)
    assert rows[0][0] == source
    call(_restore_identification, window, rows)
    assert cell(table, 0, 0).text() == "sample.vms · Cu2p"
    assert call(getitem, call(getitem, call(window._identify_rows), 0), 0) == source
    assert window._tabs.minimumHeight() >= 190


def test_identify_rows_put_dashes_where_nothing_matches_and_keep_the_score_column():
    from types import SimpleNamespace

    from autoxps.gui.main_window import _identify_cell, _identify_row_values

    best = SimpleNamespace(state="C-C", z_total=0.12, verdict="高可信")
    report = SimpleNamespace(region="C1s", source="A 路 Co2p.vgz", element="C", orbital="1s",
                             be_measured=284.8, best=best)
    assert call(_identify_row_values, report) == ["A 路 Co2p.vgz · C1s", "C 1s", "284.80", "C-C", "0.12", "高可信"]
    report.best, report.source = None, ""
    assert call(_identify_row_values, report) == ["C1s", "C 1s", "284.80", "—", "—", "无匹配"]
    # 来源为空时首列只显示区域名，不留分隔符；完整文字保留在提示里
    assert call(_identify_cell, "C1s", 0).text() == "C1s"
    assert call(_identify_cell, "C1s", 0).toolTip() == "C1s"
