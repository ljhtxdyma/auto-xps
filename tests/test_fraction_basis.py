"""原参考系数、旧峰归一权重与真实曲线的兼容回归。"""
import importlib
import json
from operator import getitem
from types import SimpleNamespace

import numpy as np
import openpyxl
import pytest

from autoxps.core.model import XPSRegion
from autoxps.core.results import (
    PEAK_REFERENCE_BASIS, RAW_REFERENCE_BASIS, analysis_notes,
    comparable_fraction_gap, refined_fraction_label,
)
from autoxps.core.session import read_workspace, save_workspace
from autoxps.fit.refine import RefineResult, refine
from autoxps.gui.navigation import _analysis_status
from autoxps.knowledge.library import ReferenceLibrary
from autoxps.paths import data_path
from autoxps.report.xlsx import export_integrated_report, export_report
from contracts import call, raises, require
from table_views import cell_text, current_table, header_text


@pytest.fixture(scope="module")
def library():
    return call(ReferenceLibrary.load, call(data_path, "references"))


@pytest.mark.parametrize("truth", [[.2, .5, .3], [.7, .1, .2], [0., .4, .6]])
def test_real_library_raw_mixture_recovers_training_coefficients(library, truth):
    counts = library.matrix().T @ truth
    region = call(XPSRegion, "Co2p", library.grid, counts)
    fitted = call(refine, region, library, np.array(truth))
    assert fitted is not None  # 精修放弃时返回 None；先断言拿到了结果，再取属性
    assert fitted.fraction_basis == RAW_REFERENCE_BASIS
    np.testing.assert_allclose(fitted.fractions, truth, atol=.005)
    assert fitted.r_squared > .9999
    np.testing.assert_allclose(fitted.model_curve * fitted.normalization_peak, counts, atol=.005)


@pytest.mark.parametrize("peaks", [[1., 1., 1.], [2., 5., 1.], [1., 10., 100.]])
@pytest.mark.parametrize("initial", [None, [.2, .5, .3]])
def test_basis_conversion_preserves_optimizer_curves_and_transforms_initial_guess(monkeypatch, peaks, initial):
    module = importlib.import_module("autoxps.fit.refine")
    grid = np.linspace(0., 10., 101)
    shapes = np.array([np.exp(-((grid-center)/.5)**2) for center in (2., 5., 8.)])
    matrix = shapes * np.array(peaks)[:, None]
    lib = call(ReferenceLibrary, {name: call(XPSRegion, name, grid, curve)
                            for name, curve in zip(("A", "B", "C"), matrix)})
    raw_truth = np.array([.2, .5, .3])
    peak_weights = raw_truth * peaks
    peak_weights /= peak_weights.sum()
    counts = .8 * peak_weights @ shapes + .05
    region = call(XPSRegion, "synthetic", grid, counts)
    expected_initial = np.ones(3) / 3 if initial is None else np.array(initial)
    expected_initial = expected_initial * peaks
    expected_initial /= expected_initial.sum()
    expected_initial = np.clip(expected_initial, .01, .99)
    expected_initial /= expected_initial.sum()

    def known_solution(residual, params, **kwargs):
        np.testing.assert_allclose([params["f0"].value, params["f1"].value], expected_initial[:2])
        params["f0"].value, params["f1"].value = peak_weights[:2]
        params["sigma_eV"].value = 0.
        params["amplitude"].value = .8 / counts.max()
        params["bg0"].value = .05 / counts.max()
        params.update_constraints()
        return SimpleNamespace(success=True, params=params, residual=residual(params))

    monkeypatch.setattr(module.lmfit, "minimize", known_solution)
    fitted = call(refine, region, lib, initial)
    assert fitted is not None  # 精修放弃时返回 None；先断言拿到了结果，再取属性
    np.testing.assert_allclose(fitted.fractions, raw_truth, atol=1e-12)
    np.testing.assert_allclose(fitted.model_curve, counts / counts.max(), atol=1e-12)
    for index, (_, curve) in enumerate(fitted.phase_curves):
        expected = .8 * raw_truth[index] * matrix[index] / (raw_truth @ peaks) / counts.max()
        np.testing.assert_allclose(curve, expected, atol=1e-12)


def legacy_analysis():
    grid = np.array([770., 780., 790.])
    refined = call(RefineResult, ["A", "B"], np.array([.8, .2]), 0., .3, .999,
                           np.array([.2, 1., .3]), grid,
                           [("A", np.array([.2, .8, .1])), ("B", np.array([0., .2, .2]))])
    return {"phases": ["A", "B"], "fractions": np.array([.2, .8]),
            "std": np.array([.01, .02]), "refined": refined}


def saved_refined(payload):
    """保存下来的第一条分析的精修结果（JSON 对象）；会话没有保存它是契约失败，不是测试代码里的异常。"""
    analyses = call(getitem, payload, "analyses")
    require(len(analyses) == 1, "会话应恰好保存一条分析")
    refined = call(getitem, call(getitem, call(getitem, analyses, 0), "result"), "refined")
    require(isinstance(refined, dict), "保存的会话应带有精修结果")
    return refined


@pytest.mark.parametrize("basis", [PEAK_REFERENCE_BASIS, RAW_REFERENCE_BASIS, "absent"])
def test_session_basis_roundtrip_retains_numbers_and_curves(tmp_path, basis):
    result = legacy_analysis()
    region = call(XPSRegion, "Co2p", result["refined"].grid, [10., 50., 15.])
    if basis != "absent":
        result["refined"].fraction_basis = basis
    path = tmp_path / "session.json"
    call(save_workspace, path, [region], {id(region): result}, [], {})
    data = json.loads(path.read_text(encoding="utf-8"))
    if basis == "absent":
        call(dict.pop, saved_refined(data), "fraction_basis")  # 历史会话没有基准声明
        path.write_text(json.dumps(data), encoding="utf-8")
    loaded = call(read_workspace, path)
    restored_region = loaded["regions"][0]
    restored = call(getitem, call(getitem, call(getitem, loaded, "analyses"), id(restored_region)), "refined")
    require(isinstance(restored, RefineResult), "读回的会话应带有精修结果")
    expected_basis = PEAK_REFERENCE_BASIS if basis == "absent" else basis
    assert restored.fraction_basis == expected_basis
    np.testing.assert_array_equal(restored.fractions, result["refined"].fractions)
    np.testing.assert_array_equal(restored.model_curve, result["refined"].model_curve)
    for (_, actual), (_, expected) in zip(restored.phase_curves, result["refined"].phase_curves):
        np.testing.assert_array_equal(actual, expected)
    call(save_workspace, path, loaded["regions"], loaded["analyses"], [], loaded["state"])
    assert call(getitem, saved_refined(json.loads(path.read_text(encoding="utf-8"))), "fraction_basis") == expected_basis


@pytest.mark.parametrize("basis", ["unknown", None, [], {}, 1])
def test_session_rejects_unknown_basis_without_overwriting_file(tmp_path, basis):
    result = legacy_analysis()
    result["refined"].fraction_basis = basis
    region = call(XPSRegion, "Co2p", result["refined"].grid, [10., 50., 15.])
    path = tmp_path / "session.json"
    path.write_text("previous", encoding="utf-8")
    raises(ValueError, save_workspace, path, [region], {id(region): result}, [], {}, match="基准")
    assert path.read_text(encoding="utf-8") == "previous"


def test_legacy_gap_is_unavailable_and_navigation_requests_review():
    result = legacy_analysis()
    assert call(comparable_fraction_gap, result) is None
    assert "最大分数差" not in call(analysis_notes, result)
    assert "旧峰归一权重" in call(analysis_notes, result)
    assert call(_analysis_status, result)[0] == "拟合待复核"
    del result["refined"].fraction_basis
    assert call(comparable_fraction_gap, result) is None
    result["refined"].fraction_basis = RAW_REFERENCE_BASIS
    assert call(comparable_fraction_gap, result) == pytest.approx(.6)
    assert "60%" in call(analysis_notes, result)
    result["fractions"] = result["refined"].fractions.copy()
    assert call(_analysis_status, result)[0] == "已精修"
    assert call(comparable_fraction_gap, dict(result, refined=None)) is None
    result["refined"].fraction_basis = "unknown"
    raises(ValueError, comparable_fraction_gap, result, match="基准")
    assert call(_analysis_status, result)[0] == "拟合待复核"


@pytest.mark.parametrize("basis,label", [(PEAK_REFERENCE_BASIS, "精修旧峰归一权重"),
                                        (RAW_REFERENCE_BASIS, "精修原参考系数")])
def test_reports_explicitly_label_basis_without_changing_values(tmp_path, basis, label):
    result = legacy_analysis()
    result["refined"].fraction_basis = basis
    region = call(XPSRegion, "Co2p", result["refined"].grid, [10., 50., 15.])
    single = call(export_report, tmp_path / "single.xlsx", region, result, result["refined"])
    integrated = call(export_integrated_report, tmp_path / "integrated.xlsx", [(region, result)])
    assert call(refined_fraction_label, result["refined"]) == label
    wb = openpyxl.load_workbook(single)
    assert wb["Summary"].cell(10, 1).value == "lmfit 精修 · " + label
    assert wb["Summary"].cell(11, 2).value == .8
    wb.close()
    wb = openpyxl.load_workbook(integrated)
    assert wb["总览"].cell(6, 10).value == "精修系数基准"
    assert wb["总览"].cell(7, 10).value == label
    assert wb["总览"].cell(7, 5).value == .8
    wb.close()


def test_zero_reference_peak_is_rejected_explicitly(library):
    lib = call(ReferenceLibrary, {"zero": call(XPSRegion, "zero", library.grid, np.zeros(len(library.grid)))})
    region = call(XPSRegion, "Co2p", library.grid, library.matrix()[0])
    raises(ValueError, refine, region, lib, match="峰高")


@pytest.mark.parametrize("peaks", [[1e-300, 1e300], [1e-300, 1e-300], [1e300, 1e300]])
@pytest.mark.parametrize("weights", [[1., 0.], [0., 1.], [.5, .5]])
def test_conversion_stays_finite_for_extreme_scales(peaks, weights):
    from autoxps.fit.refine import _initial_peak_fractions, _raw_reference_fractions

    peaks, weights = np.array(peaks), np.array(weights)
    for converted in (call(_initial_peak_fractions, weights, peaks, 3.),
                      call(_raw_reference_fractions, weights, peaks)):
        assert np.isfinite(converted).all()
        assert converted.sum() == pytest.approx(1.)
        np.testing.assert_array_equal(converted[weights == 0], 0.)


@pytest.mark.parametrize("multiplier", [1e-3, 1., 1e3])
def test_single_phase_and_common_reference_scale_preserve_coefficients(multiplier):
    grid = np.linspace(0., 10., 101)
    counts = np.exp(-((grid-5.) / .5)**2) * multiplier
    lib = call(ReferenceLibrary, {"A": call(XPSRegion, "A", grid, counts)})
    fitted = call(refine, call(XPSRegion, "single", grid, counts), lib, np.array([1.]))
    assert fitted is not None  # 精修放弃时返回 None；先断言拿到了结果，再取属性
    np.testing.assert_allclose(fitted.fractions, [1.])
    assert fitted.fraction_basis == RAW_REFERENCE_BASIS
    assert fitted.r_squared > .9999


def test_restored_gui_pages_label_each_basis_when_selected(tmp_path):
    from PySide6.QtWidgets import QApplication

    from autoxps.core.session import normalize_state
    from autoxps.gui.main_window import MainWindow
    from autoxps.gui.workspace import restore_workspace

    app = QApplication.instance() or QApplication([])
    results = [legacy_analysis(), legacy_analysis()]
    results[1]["refined"].fraction_basis = RAW_REFERENCE_BASIS
    regions = [call(XPSRegion, "Co2p", result["refined"].grid, [10., 50., 15.], {"sample_id": str(i)})
               for i, result in enumerate(results)]
    analyses = {id(region): result for region, result in zip(regions, results)}
    path = call(save_workspace, tmp_path / "gui.json", regions, analyses, [], call(normalize_state, {}, regions))
    win = call(MainWindow)
    try:
        call(restore_workspace, win, call(read_workspace, path))
        for index, label in ((0, "精修旧峰归一权重"), (1, "精修原参考系数"), (0, "精修旧峰归一权重")):
            win._tabs.setCurrentIndex(index)
            app.processEvents()
            assert header_text(current_table(win), 3) == label
            assert cell_text(current_table(win), 0, 3) == "0.80"
            assert ("最大分数差" in win._result_note.text()) == (index == 1)
    finally:
        win.close()
        app.processEvents()
