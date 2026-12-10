"""不同源文件中的同名区域必须持有各自的分析结果。"""
import numpy as np
from PySide6.QtWidgets import QApplication

from autoxps.core.model import XPSRegion
from autoxps.gui.main_window import MainWindow
from contracts import call
from table_views import cell_text, current_table


def test_same_named_regions_keep_distinct_results_and_export(tmp_path, monkeypatch):
    from autoxps.report import xlsx

    app = QApplication.instance() or QApplication([])
    win = call(MainWindow)
    try:
        for sample, scale in (("sample-A", 10), ("sample-B", 20)):
            directory = tmp_path / sample
            directory.mkdir()
            path = directory / "Fe2p.csv"
            np.savetxt(path, np.column_stack((np.arange(705, 710), np.array([1, 2, 4, 2, 1]) * scale)),
                       delimiter=",")
            call(win.load_file, path)
        assert len(win._regions) == 2, "两次导入都应进入工作区"
        assert win._regions[0].name == win._regions[1].name == "Fe2p"
        results = [
            {"phases": ["Fe metal", "Fe oxide"], "fractions": np.array(fractions),
             "std": np.array([0.01, 0.02])}
            for fractions in ([0.8, 0.2], [0.1, 0.9])
        ]
        for index, result in enumerate(results):
            win._tabs.setCurrentIndex(index)
            call(win._on_analysis_done, result)

        assert len(win._analyses) == 2
        for index in (0, 1, 0):
            win._tabs.setCurrentIndex(index)
            assert win._last_analysis is results[index]
            assert cell_text(current_table(win), 0, 1) == f"{results[index]['fractions'][0]:.2f}"

        exported = []

        def capture_export(path, region_results, identify_rows, **kwargs):
            exported.extend(region_results)
            return path

        monkeypatch.setattr(xlsx, "export_integrated_report", capture_export)
        call(win._export_workbook, tmp_path / "report.xlsx")
        assert len(exported) == 2
        for index, (region, result) in enumerate(exported):
            assert region is win._regions[index]
            assert result is results[index]
    finally:
        win.close()
        app.processEvents()


def test_batch_finish_selects_second_same_named_region_by_identity():
    app = QApplication.instance() or QApplication([])
    win = call(MainWindow)
    try:
        win._regions = [
            call(XPSRegion, name="Fe2p", be=np.arange(705.0, 710.0), counts=np.ones(5) * scale)
            for scale in (10, 20)
        ]
        result = {"phases": ["Fe metal"], "fractions": np.array([1.0]),
                  "std": np.array([0.01])}
        win._analyses[id(win._regions[1])] = result

        call(win._run_next_batch)

        assert win._current_region is win._regions[1]
        assert win._last_analysis is result
        assert len(win._analyses) == 1
        assert "批量相定量结束" in win.statusBar().currentMessage()
    finally:
        win.close()
        app.processEvents()
