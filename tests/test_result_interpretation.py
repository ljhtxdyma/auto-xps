"""CNN 与精修列独立；坐标平移和计数单位在所有曲线中一致。"""
from operator import getitem

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from autoxps.core.results import RAW_REFERENCE_BASIS, analysis_notes, model_counts_scale
from autoxps.fit.refine import RefineResult
from autoxps.gui.main_window import MainWindow
from contracts import call, raises, require
from table_views import cell, cell_text, current_table, header_text


@pytest.fixture
def result_window(tmp_path):
    app = QApplication.instance() or QApplication([])
    path = tmp_path / "Co2p.csv"
    np.savetxt(path, [[770, 20], [771, 100], [772, 60], [773, 10]], delimiter=",")
    win = call(MainWindow)
    call(win.load_file, path)
    region = win._current_region
    require(region is not None, "夹具应先导入一条谱并选中它")  # 失败由 conftest 在调用阶段以断言报出
    require(win._tabs.count() == 2, "夹具导入后应有区域页和日志页")  # 区域页被误删时用例取不到表格
    grid = np.array([770., 772., 773.])
    curve = np.array([20., 60., 10.]) / 60
    refined = call(RefineResult, ["Co metal", "CoO"], np.array([.1, .9]), 0., .3, .99,
                           curve, grid, [("CoO", curve)], normalization_peak=60.,
                           fraction_basis=RAW_REFERENCE_BASIS)
    result = {"phases": refined.phases, "fractions": np.array([.7, .3]),
              "std": np.array([.03, .04]), "refined": refined}
    call(win._on_analysis_done, result)
    yield win, region, result
    win.close()
    app.processEvents()


def test_cnn_spread_is_attached_only_to_cnn_fraction(result_window):
    win, _, _ = result_window
    table = current_table(win)
    assert [cell_text(table, 0, i) for i in range(4)] == ["Co metal", "0.70", "±0.03", "0.10"]
    assert [cell_text(table, 1, i) for i in range(4)] == ["CoO", "0.30", "±0.04", "0.90"]
    assert cell(table, 1, 0).font().bold()
    assert "不是精修置信区间" in win._result_note.text()
    assert "未达标案例" in win._result_note.text()
    assert "60%" in win._result_note.text()


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("shift", [-1.4, 0., 2.3])
def test_model_components_and_residual_share_calibrated_units(result_window, normalized, shift):
    win, region, result = result_window
    win._manual_shift = shift
    win._view_flags.update(normalize=normalized, residual=True, raw=False)
    call(win._render_current)
    raw_item = win.canvas._raw_item
    require(raw_item is not None, "重新绘制后原始谱曲线应已建立")  # 为 None 时测试代码会在 isVisible 上报错
    assert not raw_item.isVisible()
    curves = {item.name(): call(item.getData) for item in win.canvas._analysis_items}
    refined = call(getitem, result, "refined")
    for name in ("CoO", "拟合包络", "残差"):  # 相分量、拟合包络、残差三条曲线都要画出来
        np.testing.assert_allclose(call(getitem, call(getitem, curves, name), 0), call(getattr, refined, "grid") + shift)
    divisor = 100. if normalized else 1.
    np.testing.assert_allclose(call(getitem, call(getitem, curves, "拟合包络"), 1), [20/divisor, 60/divisor, 10/divisor])
    np.testing.assert_allclose(call(getitem, call(getitem, curves, "残差"), 1), np.full(3, -.18 * 60/divisor), atol=1e-12)
    np.testing.assert_equal(region.be, [770, 771, 772, 773])


def test_result_notes_distinguish_unconverged_good_and_poor_fit(result_window):
    win, region, result = result_window
    nofit = dict(result, refined=None)
    call(win._display_analysis, nofit)
    assert cell_text(current_table(win), 0, 3) == "—"
    assert "仅有 CNN" in win._result_note.text()
    assert win.canvas._summary_label.isHidden()
    assert call(model_counts_scale, region, None) == 100.
    result["fractions"] = result["refined"].fractions.copy()
    assert "建议人工复核" not in call(analysis_notes, result)
    result["refined"].r_squared = .1
    result["phases"] = ["Cu metal", "Cu2O"]
    result["refined"].phases = list(result["phases"])
    note = call(analysis_notes, result)
    assert "拟合不足" in note and "Cu LMM" in note


def test_reordered_phases_align_in_table_and_comparison(result_window):
    win, _, result = result_window
    result["fractions"] = np.array([.1, .9])
    result["refined"].phases = ["CoO", "Co metal"]
    result["refined"].fractions = np.array([.9, .1])
    call(win._display_analysis, result)
    assert cell_text(current_table(win), 0, 3) == "0.10"
    assert cell_text(current_table(win), 1, 3) == "0.90"
    assert "最大分数差" not in win._result_note.text()


def test_legacy_weights_stay_visible_with_explicit_basis_and_no_false_gap(result_window):
    from autoxps.core.results import PEAK_REFERENCE_BASIS

    win, _, result = result_window
    result["refined"].fraction_basis = PEAK_REFERENCE_BASIS
    call(win._display_analysis, result)
    table = current_table(win)
    assert cell_text(table, 0, 3) == "0.10"
    assert header_text(table, 3) == "精修旧峰归一权重"
    assert "历史结果" in win._result_note.text()
    assert "最大分数差" not in win._result_note.text()
    result["refined"].fraction_basis = RAW_REFERENCE_BASIS
    call(win._display_analysis, result)
    assert header_text(table, 3) == "精修原参考系数"
    assert "60%" in win._result_note.text()


@pytest.mark.parametrize("phases", [["Co metal", "Co metal"], ["missing", "CoO"]])
def test_ambiguous_phase_labels_are_rejected(result_window, phases):
    from autoxps.core.results import aligned_refined_fractions

    _, _, result = result_window
    result["refined"].phases = phases
    raises(ValueError, aligned_refined_fractions, result, match="相")


@pytest.mark.parametrize("phases,refined_phases", [
    (["Co metal", "Co metal"], None), (["CoO", "CoO"], None), (["CoO", "CoO"], ["CoO", "CoO"]),
])
def test_duplicate_phase_names_on_either_side_are_reported_as_duplicates(result_window, phases, refined_phases):
    """CNN 与精修任何一侧出现重复相名都按“重复相名”报错；两侧重复且相同时不能静默通过。"""
    from autoxps.core.results import aligned_refined_fractions

    _, _, result = result_window
    result["phases"] = phases
    if refined_phases is not None:
        result["refined"].phases = refined_phases
        result["refined"].fractions = np.array([.5, .5])
    raises(ValueError, aligned_refined_fractions, result, match="重复相名")


@pytest.mark.parametrize("r_squared,flagged", [(1., False), (.95, False), (.949, True)])
def test_poor_fit_is_flagged_only_below_ninety_five_percent(result_window, r_squared, flagged):
    _, _, result = result_window
    result["refined"].r_squared = r_squared
    assert ("拟合不足" in call(analysis_notes, result)) is flagged


def test_refine_records_actual_resampled_peak():
    from autoxps.core.model import XPSRegion
    from autoxps.fit.refine import refine
    from autoxps.knowledge.library import ReferenceLibrary
    from autoxps.paths import data_path

    library = call(ReferenceLibrary.load, call(data_path, "references"))
    region = call(XPSRegion, "Co2p", library.grid, library.matrix()[0])
    fitted = call(refine, region, library)
    assert fitted is not None
    assert fitted.normalization_peak == pytest.approx(region.resample_onto(fitted.grid).counts.max())


def test_smoothing_and_normalization_use_one_divisor(result_window):
    from autoxps.core.model import XPSRegion
    from autoxps.gui.canvas import smooth_counts

    win, _, result = result_window
    counts = np.full(15, 10.)
    counts[7] = 110.
    region = call(XPSRegion, "Co2p", np.arange(770., 785.), counts)
    win._current_region = region
    fitted = call(getitem, result, "refined")
    fitted.grid = region.be.copy()
    fitted.model_curve = counts / 110.
    fitted.normalization_peak = 110.
    fitted.phase_curves = []
    win._view_flags.update(smooth=True, normalize=True, residual=True)
    call(win._render_current)
    divisor = float(call(smooth_counts, counts).max())
    assert divisor < counts.max()
    raw_data = call(call(getattr, win.canvas._raw_item, "getData"))
    np.testing.assert_allclose(call(getitem, raw_data, 1), call(smooth_counts, counts) / divisor)
    curves = {item.name(): call(getitem, call(item.getData), 1) for item in win.canvas._analysis_items}
    np.testing.assert_allclose(call(getitem, curves, "拟合包络"), counts / divisor)
    np.testing.assert_allclose(call(getitem, curves, "残差"), np.full(15, -.18 * 110 / divisor), atol=1e-12)


@pytest.mark.parametrize("peak", [0., 1e-15])
def test_normalizer_preserves_tiny_positive_counts(peak):
    from autoxps.core.model import XPSRegion
    from autoxps.gui.canvas import display_arrays

    region = call(XPSRegion, "tiny", [1, 2, 3], [0., peak, 0.])
    packed = call(display_arrays, region, False, True, 0.)
    _, values = call(getitem, packed, 0), call(getitem, packed, 1)
    np.testing.assert_allclose(values, [0., float(peak > 0), 0.])
