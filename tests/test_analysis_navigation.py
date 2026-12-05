"""区域导航只读取分析结果，不得把旧结果写入新区域或推进后台队列。"""
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from autoxps.gui.main_window import MainWindow
from contracts import call, require
from table_views import cell_text, current_table


@pytest.fixture
def navigation_window(tmp_path):
    app = QApplication.instance() or QApplication([])
    win = call(MainWindow)
    for name, start in (("Fe2p", 705), ("Cu2p", 930)):
        path = tmp_path / f"{name}.csv"
        np.savetxt(path, np.column_stack((np.arange(start, start + 5), [1, 2, 4, 2, 1])),
                   delimiter=",")
        call(win.load_file, path)
    require(len(win._regions) == 2, "夹具导入的两条谱应全部进入工作区")  # 失败由 conftest 在调用阶段以断言报出
    win._tabs.setCurrentIndex(0)
    yield win
    win.close()
    app.processEvents()


def result_for(phase):
    return {"phases": [phase], "fractions": np.array([1.0]), "std": np.array([0.02])}


@pytest.mark.parametrize("missing", ["region", "analysis"])
def test_redraw_requires_a_selected_region_and_its_result(navigation_window, monkeypatch, missing):
    win = navigation_window
    win._last_analysis = result_for("iron-only-phase")
    if missing == "region":
        win._current_region = None
    else:
        win._last_analysis = None
    displayed = []
    monkeypatch.setattr(win, "_display_analysis", displayed.append)
    call(win._redraw_analysis)
    assert displayed == []


def test_switch_to_unanalyzed_region_does_not_copy_result(navigation_window, monkeypatch, tmp_path):
    win = navigation_window
    iron = result_for("iron-only-phase")
    call(win._on_analysis_done, iron)
    first = win._current_region
    require(first is not None, "夹具切到第一页后应有当前区域")
    win.canvas.show_analysis([], model=(first.be, first.counts))
    win.canvas.show_summary("Fe2p lmfit R²=0.99")
    registered = dict(win._analyses)

    win._tabs.setCurrentIndex(1)

    assert win._current_region is win._regions[1]
    assert win._last_analysis is None
    assert win._analyses == registered
    assert current_table(win).rowCount() == 0
    assert not win.canvas._analysis_items
    assert win.canvas._summary_label.isHidden()
    from autoxps.report import xlsx
    from PySide6.QtWidgets import QFileDialog
    exported = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "all.xlsx"), ""))
    monkeypatch.setattr(xlsx, "export_report", lambda path, region, cnn, refined, **kw:
                        exported.append((region, cnn)) or path)
    call(win._on_export_clicked)
    assert len(exported) == 1, "已有结果的全工作区报告应导出一次"
    assert exported[0][0] is win._regions[0]
    assert exported[0][1]["phases"] == ["iron-only-phase"]
    assert win._last_analysis is None  # 全工作区报告不会把已有结果移植到当前未分析谱


def test_switch_restores_each_regions_result_and_export(navigation_window, monkeypatch, tmp_path):
    from autoxps.report import xlsx

    win = navigation_window
    iron, copper = result_for("iron-only-phase"), result_for("copper-only-phase")
    call(win._on_analysis_done, iron)
    win._tabs.setCurrentIndex(1)
    call(win._on_analysis_done, copper)

    for index, result in ((0, iron), (1, copper), (0, iron)):
        win._tabs.setCurrentIndex(index)
        assert win._last_analysis is result
        assert cell_text(current_table(win), 0, 0) == result["phases"][0]
        assert win._analyses[id(win._regions[0])] is iron
        assert win._analyses[id(win._regions[1])] is copper

    exported = []

    def capture_export(path, region_results, identify_rows, **kwargs):
        exported.extend(region_results)
        return Path(path)

    monkeypatch.setattr(xlsx, "export_integrated_report", capture_export)
    call(win._export_workbook, tmp_path / "report.xlsx")
    assert len(exported) == 2
    assert exported[0][0] is win._regions[0] and exported[0][1] is iron
    assert exported[1][0] is win._regions[1] and exported[1][1] is copper


@pytest.mark.parametrize("view", ["smooth", "normalize", "components", "model", "residual"])
def test_display_redraw_does_not_register_result_or_advance_batch(navigation_window, monkeypatch, view):
    win = navigation_window
    iron = result_for("iron-only-phase")
    call(win._on_analysis_done, iron)
    win._batch_region = win._regions[1]
    win._batch_queue = [win._regions[0]]
    advanced = []
    monkeypatch.setattr(win, "_run_next_batch", lambda: advanced.append(True))

    call(win._toggle_view, view, True)

    assert not advanced
    assert list(win._analyses) == [id(win._regions[0])]
    assert win._analyses[id(win._regions[0])] is iron
    assert win._last_analysis is iron
    assert win._batch_region is win._regions[1]
    assert win._batch_queue == [win._regions[0]]
