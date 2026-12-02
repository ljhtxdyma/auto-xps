"""荷电校准只改导出能量坐标，不应错移对应的数据或模型强度。"""
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QFileDialog

from autoxps.core.model import XPSRegion
from autoxps.gui.main_window import MainWindow
from contracts import call


@pytest.mark.parametrize("shift", [-1.25, 0.0, 0.75])
def test_csv_calibration_preserves_data_model_alignment(tmp_path, monkeypatch, shift):
    app = QApplication.instance() or QApplication([])
    win = call(MainWindow)
    try:
        energy = np.arange(930.0, 935.0)
        counts = np.array([1.0, 3.0, 5.0, 3.0, 1.0])
        region = call(XPSRegion, name="Cu2p", be=energy.copy(), counts=counts.copy())
        # Deliberately coarser model grid: interpolation is required before export.
        refined = SimpleNamespace(grid=energy[::2], model_curve=counts[::2] / counts.max())
        win._regions = [region]
        win._current_region = region
        win._last_analysis = {"refined": refined}
        win._analyses[id(region)] = win._last_analysis
        win._manual_shift = shift
        target = tmp_path / "calibrated.csv"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))

        call(win._on_export_csv)

        data = np.loadtxt(target, delimiter=",", skiprows=1)
        np.testing.assert_allclose(data[:, 0], energy + shift)
        np.testing.assert_allclose(data[:, 1], counts)
        np.testing.assert_allclose(data[:, 2], counts)
        np.testing.assert_array_equal(region.be, energy)
        np.testing.assert_array_equal(region.counts, counts)
    finally:
        win.close()
        app.processEvents()
