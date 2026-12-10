"""会话编解码的边界取值：恰好合法的值必须原样读回，越过一档的值必须被拒绝。"""
import json
from operator import getitem

import numpy as np
import pytest

from autoxps.core.fit_diagnostics import FitDiagnostics
from autoxps.core.model import XPSRegion
from autoxps.core.results import PEAK_REFERENCE_BASIS, RAW_REFERENCE_BASIS
from autoxps.core.session import read_workspace, save_workspace
from autoxps.fit.refine import RefineResult
from contracts import call, raises, require

GRID = np.arange(5.) + 780


@pytest.fixture
def session(tmp_path):
    """一条谱、一份带精修和诊断的分析；R²、归一化峰高和指标都取在边界上。

    返回 (载荷, load, reject)：改写载荷后，load 约定它能读回，reject 约定它被 ValueError 拒绝。
    """
    region = call(XPSRegion, "Co2p", GRID, np.array([4., 7., 12., 6., 3.]))
    refined = call(RefineResult,
        phases=["Co"], fractions=np.array([1.]), shift_eV=0., sigma_eV=.5, r_squared=1.,
        grid=GRID.copy(), model_curve=region.counts / 12, normalization_peak=.5,
        diagnostics=call(FitDiagnostics, 5, .1, .2, 1.5, ()),
    )
    result = {"phases": ["Co"], "fractions": np.array([1.]), "std": np.array([.01]), "refined": refined}
    path = tmp_path / "边界.axp.json"
    call(save_workspace, path, [region], {id(region): result}, [], {})
    payload = json.loads(path.read_text(encoding="utf-8"))
    # 各用例直接改写保存下来的精修结果和诊断：会话没有保存它们是契约失败，不是测试代码里的 TypeError、KeyError
    require(isinstance(call(getitem, saved_refined(payload), "diagnostics"), dict), "保存的会话应带有诊断")

    def store(payload):
        path.write_text(json.dumps(payload), encoding="utf-8")

    def load(payload):
        store(payload)
        return call(read_workspace, path)

    def reject(payload):
        store(payload)
        raises(ValueError, read_workspace, path)

    return payload, load, reject


def saved_refined(payload):
    """保存下来的那条分析的精修结果（JSON 对象）。"""
    analyses = call(getitem, payload, "analyses")
    require(len(analyses) == 1, "会话应恰好保存一条分析")
    refined = call(getitem, call(getitem, call(getitem, analyses, 0), "result"), "refined")
    require(isinstance(refined, dict), "保存的会话应带有精修结果")
    return refined


def refined_of(loaded):
    regions = call(getitem, loaded, "regions")
    require(len(regions) == 1, "读回的会话应恰好有一个区域")
    refined = call(getitem, call(getitem, call(getitem, loaded, "analyses"), id(call(getitem, regions, 0))), "refined")
    require(isinstance(refined, RefineResult), "读回的会话应带有精修结果")
    return refined


def test_reference_payload_reads_back_at_its_boundary_values(session):
    payload, load, _ = session
    refined = refined_of(load(payload))
    assert refined.r_squared == 1. and refined.normalization_peak == .5
    assert refined.diagnostics == call(FitDiagnostics, 5, .1, .2, 1.5, ())


@pytest.mark.parametrize("value,valid", [(1., True), (1. + 1e-9, True), (1. + 1e-7, False), (0., True)])
def test_r_squared_may_reach_one_but_not_exceed_it(session, value, valid):
    payload, load, reject = session
    payload["analyses"][0]["result"]["refined"]["r_squared"] = value
    if valid:
        assert refined_of(load(payload)).r_squared == value
    else:
        reject(payload)


@pytest.mark.parametrize("value", [0., -1., True, "1"])
def test_normalization_peak_must_be_a_positive_number(session, value):
    payload, _, reject = session
    payload["analyses"][0]["result"]["refined"]["normalization_peak"] = value
    reject(payload)


@pytest.mark.parametrize("n_points,lag1,watson,valid", [
    (2, None, 1.5, True), (2, None, None, True), (2, .2, 1.5, False),
    (3, .2, 1.5, True), (3, None, 1.5, True), (3, .2, None, False),
    (5, .2, 4., True), (5, .2, 0., False), (5, None, 0., True), (5, None, 4., True),
    (5, -1., 1.5, True), (5, 1., 1.5, True), (5, .2, -0.01, False), (5, .2, 4.01, False),
])
def test_undefined_lag_one_follows_point_count_and_durbin_watson(session, n_points, lag1, watson, valid):
    """少于 3 点或 DW 为 0 时一阶相关无定义，必须留空；其余情况三个指标都必须保留。"""
    payload, load, reject = session
    payload["analyses"][0]["result"]["refined"]["diagnostics"].update(
        n_points=n_points, residual_lag1=lag1, durbin_watson=watson)
    if valid:
        assert refined_of(load(payload)).diagnostics == call(FitDiagnostics, n_points, .1, lag1, watson, ())
    else:
        reject(payload)


def bound_claim(parameter, side, value, lower, upper):
    return {"parameter": parameter, "side": side, "value": value, "lower": lower, "upper": upper,
            "tolerance": (upper - lower) * 1e-4}


@pytest.mark.parametrize("side,value,valid", [
    ("lower", .2, True), ("lower", .2 + 4e-5, True), ("lower", .2 + 2e-4, False),
    ("upper", 1., True), ("upper", 1. - 4e-5, True), ("upper", 1. - 2e-4, False),
    ("lower", 1., False), ("upper", .2, False),
])
def test_bound_hit_must_sit_within_one_tolerance_of_its_recorded_side(session, side, value, valid):
    payload, load, reject = session
    payload["analyses"][0]["result"]["refined"]["diagnostics"]["bound_hits"] = [
        bound_claim("amplitude", side, value, .2, 1.)]
    if valid:
        assert refined_of(load(payload)).diagnostics.bound_hits[0].value == pytest.approx(value)
    else:
        reject(payload)


@pytest.mark.parametrize("factor", [1.5, .5])
def test_tolerance_must_equal_one_ten_thousandth_of_the_span(session, factor):
    payload, _, reject = session
    claim = bound_claim("bg1", "upper", 1., .2, 1.)
    claim["tolerance"] *= factor
    payload["analyses"][0]["result"]["refined"]["diagnostics"]["bound_hits"] = [claim]
    reject(payload)


@pytest.mark.parametrize("be,counts,valid", [
    ([284., 285.], [1., 2.], True), ([284.], [1.], False),
    ([284., 284.], [1., 2.], False), ([285., 284.], [1., 2.], False),
])
def test_grid_needs_at_least_two_strictly_increasing_points(session, be, counts, valid):
    payload, load, reject = session
    payload["analyses"] = []
    region = payload["regions"][0]
    region["be"], region["counts"] = be, counts
    if valid:
        loaded = load(payload)
        assert list(loaded["regions"][0].be) == be and loaded["analyses"] == {}
    else:
        reject(payload)


@pytest.mark.parametrize("value,valid", [
    (.5, True), (1486.6, True), (0, False), (-1., False), (True, False), ("1486.6", False),
])
def test_photon_energy_must_be_a_positive_number(session, value, valid):
    payload, load, reject = session
    payload["regions"][0]["meta"]["hv"] = value
    if valid:
        assert load(payload)["regions"][0].meta["hv"] == value
    else:
        reject(payload)


@pytest.mark.parametrize("key", ["source", "source_path", "import_source", "sample_id"])
def test_source_fields_must_be_strings(session, key):
    payload, _, reject = session
    payload["regions"][0]["meta"][key] = 1
    reject(payload)


@pytest.mark.parametrize("key", ["group", "position"])
@pytest.mark.parametrize("value", [True, [1], {"name": 1}])
def test_group_and_position_are_text_or_numbers(session, key, value):
    payload, _, reject = session
    payload["regions"][0]["meta"][key] = value
    reject(payload)


def test_numbers_beyond_double_range_are_rejected_as_invalid_sessions(session):
    payload, _, reject = session
    payload["analyses"][0]["result"]["refined"]["shift_eV"] = 10 ** 400
    reject(payload)  # float() 的溢出必须转成 ValueError


def use_phases(payload, names, fractions):
    result = payload["analyses"][0]["result"]
    for target in (result, result["refined"]):
        target["phases"], target["fractions"] = names, fractions
    result["std"] = [.01] * len(names)


@pytest.mark.parametrize("names,fractions,valid", [
    (["Co", "CoO"], [.5, .5], True), (["Co", "Co"], [.5, .5], False),
    ([""], [1.], False), ([], [], False), (["Co", None], [.5, .5], False),
])
def test_phase_names_are_nonempty_unique_strings(session, names, fractions, valid):
    payload, load, reject = session
    use_phases(payload, names, fractions)
    if valid:
        assert refined_of(load(payload)).phases == names
    else:
        reject(payload)


def test_refined_phase_set_must_match_the_analysis(session):
    payload, _, reject = session
    use_phases(payload, ["Co", "CoO"], [.5, .5])
    payload["analyses"][0]["result"]["refined"]["phases"] = ["Co", "Cu2O"]
    reject(payload)


def curve_payload(payload, curves):
    payload["analyses"][0]["result"]["refined"]["phase_curves"] = curves


@pytest.mark.parametrize("curves,valid", [
    ([["Co", [1., 1., 1., 1., 1.]]], True),
    ([["Cu", [1., 1., 1., 1., 1.]]], False),
    ([["Co", [1., 1., 1., 1., 1.]], ["Co", [1., 1., 1., 1., 1.]]], False),
    ([["Co", [1., 2., 3.]]], False), ([["Co", 1.]], False),
    ([["Co", [1., 1., 1., 1., 1.], 0]], False),
])
def test_phase_curves_match_the_phase_set_and_the_grid(session, curves, valid):
    payload, load, reject = session
    curve_payload(payload, curves)
    if valid:
        loaded = refined_of(load(payload)).phase_curves
        assert [name for name, _ in loaded] == ["Co"] and loaded[0][1].tolist() == [1.] * 5
    else:
        reject(payload)


@pytest.mark.parametrize("basis,valid", [
    (RAW_REFERENCE_BASIS, True), (PEAK_REFERENCE_BASIS, True), ("area", False), (None, False),
])
def test_fraction_basis_is_one_of_the_two_known_markers(session, basis, valid):
    payload, load, reject = session
    payload["analyses"][0]["result"]["refined"]["fraction_basis"] = basis
    if valid:
        assert refined_of(load(payload)).fraction_basis == basis
    else:
        reject(payload)


@pytest.mark.parametrize("field,value,valid", [
    ("current_region", True, False), ("current_region", 0, True), ("current_region", 1, False),
    ("current_tab", True, False), ("current_tab", "identify", True), ("current_tab", "分析", False),
    ("overlay_indices", [0, 0], False), ("overlay_indices", [True], False),
    ("overlay_indices", [0], True), ("overlay_indices", [], True),
    ("theme", "dark", False),
])
def test_state_references_are_integers_within_range(session, field, value, valid):
    payload, load, reject = session
    payload["state"][field] = value
    if valid:
        assert load(payload)["state"][field] == value
    else:
        reject(payload)


@pytest.mark.parametrize("bounds,valid", [
    ([[0., 10.], [0., 5.]], True), ([[10., 0.], [0., 5.]], False), ([[5., 5.], [0., 5.]], False),
    ([[0., 10.]], False), ([[0., 10.], [0., 5.], [0., 5.]], False), ([[0., 10.], [0.]], False),
])
def test_view_range_needs_two_ascending_axes(session, bounds, valid):
    payload, load, reject = session
    payload["state"]["view_range"] = bounds
    if valid:
        assert load(payload)["state"]["view_range"] == bounds
    else:
        reject(payload)


ROW = ["sample · Co2p", "Co", 780.5, "CoO", .25, "通过"]


@pytest.mark.parametrize("row,valid", [
    (ROW, True), (ROW[:5], False), (ROW + [1], False), ([ROW[0], ["Cu"], *ROW[2:]], False),
])
def test_identify_rows_have_six_scalar_cells(session, row, valid):
    payload, load, reject = session
    payload["state"]["identify_rows"] = [row]
    if valid:
        assert load(payload)["state"]["identify_rows"] == [ROW]
    else:
        reject(payload)


def test_calibrations_reference_known_samples_with_numeric_shifts(session):
    payload, load, reject = session
    key = payload["state"]["sample_keys"][0]
    payload["state"]["calibrations"] = {key: .5}
    assert load(payload)["state"]["calibrations"] == {key: .5}
    for shift in ("0.5", True):
        payload["state"]["calibrations"] = {key: shift}
        reject(payload)
    payload["state"]["calibrations"] = {"别的样品": .5}
    reject(payload)


def test_view_flags_merge_into_the_defaults_and_must_be_booleans(session):
    payload, load, reject = session
    payload["state"]["view_flags"] = {"smooth": True}
    flags = load(payload)["state"]["view_flags"]
    assert flags["smooth"] is True and flags["raw"] is True and flags["normalize"] is False
    payload["state"]["view_flags"] = {"smooth": 1}
    reject(payload)
    payload["state"]["view_flags"] = {"zoom": True}
    reject(payload)


def test_sample_keys_must_match_the_regions_sources(session):
    payload, _, reject = session
    payload["state"]["sample_keys"] = ["别的样品"]
    reject(payload)


def test_session_text_indents_each_level_by_one_space(tmp_path):
    path = tmp_path / "缩进.axp.json"
    call(save_workspace, path, [call(XPSRegion, "C1s", GRID, np.arange(5.))], {}, [], {})
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[1] == ' "format": "autoxps-session",' and lines[4] == "  {"


def test_metadata_holds_only_json_types_before_any_file_is_written(tmp_path):
    path = tmp_path / "meta.axp.json"
    plain = call(XPSRegion, "C1s", GRID, np.arange(5.), {"pair": (1, 2)})
    call(save_workspace, path, [plain], {}, [], {})
    assert json.loads(path.read_text(encoding="utf-8"))["regions"][0]["meta"] == {"pair": [1, 2]}
    path.unlink()
    for meta in ({"scale": np.float64(1.)}, {"count": np.int64(1)}, {1: "x"}, {"flag": {1, 2}}):
        region = call(XPSRegion, "C1s", GRID, np.arange(5.), meta)
        raises(ValueError, save_workspace, path, [region], {}, [], {})
        assert not path.exists()
