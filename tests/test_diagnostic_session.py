"""Diagnostics survive a portable session; corrupt claims cannot become valid results."""
import copy
import json
from operator import getitem, setitem

import numpy as np
import pytest

from autoxps.core.fit_diagnostics import FitDiagnostics, ParameterBoundHit
from autoxps.core.model import XPSRegion
from autoxps.core.session import read_workspace, save_workspace
from autoxps.fit.refine import RefineResult
from contracts import call, raises, require


@pytest.fixture
def diagnostic_session(tmp_path):
    grid = np.arange(5.) + 780
    region = call(XPSRegion, "Co2p", grid, np.array([4., 7., 12., 6., 3.]))
    diagnostics = call(FitDiagnostics,
        n_points=5, residual_rmse=.02, residual_lag1=.3, durbin_watson=1.4,
        bound_hits=(call(ParameterBoundHit, "shift_eV", "upper", 2.9999, -3., 3., .0006),
                    call(ParameterBoundHit, "sigma_eV", "lower", 0., 0., 2., .0002)),
    )
    refined = call(RefineResult,
        phases=["Co"], fractions=np.array([1.]), shift_eV=2.9999, sigma_eV=0.,
        r_squared=.98, grid=grid.copy(), model_curve=region.counts / 12,
        diagnostics=diagnostics,
    )
    result = {"phases": ["Co"], "fractions": np.array([1.]), "std": np.array([.01]),
              "refined": refined}
    path = tmp_path / "diagnostic.axp.json"
    call(save_workspace, path, [region], {id(region): result}, [], {})
    payload = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(call(getitem, _saved_refined(payload), "diagnostics"), dict), "保存的会话应带有诊断")
    return path, payload, diagnostics


def _saved_refined(payload):
    """保存下来的那份精修结果。会话里没有它、或它不是带字段的对象时是契约失败，不是测试代码里的异常。"""
    analyses = call(getitem, payload, "analyses")
    require(isinstance(analyses, list) and len(analyses) == 1, "会话应恰好保存一条分析")
    result = call(getitem, call(getitem, analyses, 0), "result")
    require(isinstance(result, dict), "保存的分析应是带字段的对象")
    refined = call(getitem, result, "refined")
    require(isinstance(refined, dict), "保存的分析应带有精修结果")
    return refined


def _result(loaded):
    """读回的工作区里那份精修结果；工作区里没有它时是契约失败。"""
    regions = call(getitem, loaded, "regions")
    require(len(regions) == 1, "读回的会话应恰好有一个区域")
    return call(getitem, call(getitem, call(getitem, loaded, "analyses"), id(call(getitem, regions, 0))),
                "refined")


def _workspace(loaded):
    """读回的工作区里传给 save_workspace 的四项。"""
    return [call(getitem, loaded, key) for key in ("regions", "analyses", "sources", "state")]


def test_diagnostics_roundtrip_and_resave(diagnostic_session):
    path, payload, expected = diagnostic_session
    loaded = call(read_workspace, path)
    actual = call(getattr, _result(loaded), "diagnostics")
    assert actual == expected
    assert actual is not expected
    assert isinstance(actual.bound_hits, tuple)
    call(save_workspace, path, *_workspace(loaded))
    assert json.loads(path.read_text(encoding="utf-8")) == payload


@pytest.mark.parametrize("omit", [False, True])
def test_historical_session_does_not_invent_diagnostics(diagnostic_session, omit):
    path, payload, _ = diagnostic_session
    refined = _saved_refined(payload)
    if omit:
        call(dict.pop, refined, "diagnostics")
    else:
        call(setitem, refined, "diagnostics", None)
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = call(read_workspace, path)
    assert call(getattr, _result(loaded), "diagnostics") is None
    call(save_workspace, path, *_workspace(loaded))
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert "diagnostics" not in _saved_refined(saved)


@pytest.mark.parametrize("field,value", [
    ("version", 2), ("version", True), ("version", 1.),
    ("n_points", True), ("n_points", 1), ("n_points", 6), ("n_points", 5.),
    ("residual_rmse", -1.), ("residual_rmse", True), ("residual_rmse", "0.1"),
    ("residual_lag1", 1.01), ("residual_lag1", -1.01), ("residual_lag1", False),
    ("durbin_watson", -0.01), ("durbin_watson", 4.01),
    ("bound_hits", {}), ("bound_hits", [None]),
])
def test_invalid_diagnostic_fields_rejected(diagnostic_session, field, value):
    path, payload, _ = diagnostic_session
    diagnostic = call(getitem, _saved_refined(payload), "diagnostics")
    call(setitem, diagnostic, field, value)
    path.write_text(json.dumps(payload), encoding="utf-8")
    raises(ValueError, read_workspace, path)


@pytest.mark.parametrize("field,value", [
    ("parameter", "f0"), ("parameter", []), ("side", "top"), ("side", {}),
    ("lower", 4.), ("upper", -4.), ("value", 3.1), ("value", 0.),
    ("tolerance", 0.), ("tolerance", .1), ("value", True), ("upper", "3"),
])
def test_invalid_bound_claims_rejected(diagnostic_session, field, value):
    path, payload, _ = diagnostic_session
    hits = call(getitem, call(getitem, _saved_refined(payload), "diagnostics"), "bound_hits")
    call(setitem, call(getitem, hits, 0), field, value)
    path.write_text(json.dumps(payload), encoding="utf-8")
    raises(ValueError, read_workspace, path)


@pytest.mark.parametrize("corruption", ["extra", "missing", "hit_extra", "duplicate", "nan"])
def test_diagnostic_schema_is_strict(diagnostic_session, corruption):
    path, payload, _ = diagnostic_session
    diagnostic = call(getitem, _saved_refined(payload), "diagnostics")
    hits = call(getitem, diagnostic, "bound_hits")
    if corruption == "extra":
        call(setitem, diagnostic, "confidence", .99)
    elif corruption == "missing":
        call(dict.pop, diagnostic, "n_points")
    elif corruption == "hit_extra":
        call(setitem, call(getitem, hits, 0), "accepted", True)
    elif corruption == "duplicate":
        call(list.append, hits, copy.deepcopy(call(getitem, hits, 0)))
    else:
        call(setitem, diagnostic, "residual_rmse", float("nan"))
    path.write_text(json.dumps(payload), encoding="utf-8")
    raises(ValueError, read_workspace, path)


def test_undefined_metrics_and_empty_bounds_are_valid(diagnostic_session):
    path, payload, _ = diagnostic_session
    diagnostic = call(getitem, _saved_refined(payload), "diagnostics")
    call(dict.update, diagnostic, residual_rmse=0., residual_lag1=None, durbin_watson=None, bound_hits=[])
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert call(getattr, _result(call(read_workspace, path)), "diagnostics") == call(FitDiagnostics, 5, 0., None, None, ())


def test_bound_span_too_narrow_for_its_tolerance_is_rejected(diagnostic_session):
    """边界的容差按跨度的万分之一记：跨度小到容差下溢为 0 时边界无效，不能因为“跨度有限”就放行。"""
    path, payload, _ = diagnostic_session
    call(setitem, call(getitem, _saved_refined(payload), "diagnostics"), "bound_hits",
         [{"parameter": "amplitude", "side": "lower", "value": 0., "lower": 0., "upper": 5e-324, "tolerance": 0.}])
    path.write_text(json.dumps(payload), encoding="utf-8")
    raises(ValueError, read_workspace, path, match="诊断边界跨度无效")


def test_corrupt_diagnostics_cannot_overwrite_existing_session(diagnostic_session):
    path, _, _ = diagnostic_session
    before = path.read_bytes()
    loaded = call(read_workspace, path)
    call(setattr, _result(loaded), "diagnostics", call(FitDiagnostics, 5, -1., None, None, ()))
    raises(ValueError, save_workspace, path, *_workspace(loaded))
    assert path.read_bytes() == before


@pytest.mark.parametrize("change", ["shift", "fwhm", "zero_rmse", "two_points", "no_dw", "constant"])
def test_contradictory_diagnostics_rejected(diagnostic_session, change):
    path, payload, _ = diagnostic_session
    refined = _saved_refined(payload)
    diagnostic = call(getitem, refined, "diagnostics")
    if change == "shift":
        call(setitem, refined, "shift_eV", 0.)
    elif change == "fwhm":
        call(setitem, refined, "sigma_eV", 1.)
    elif change == "zero_rmse":
        call(setitem, diagnostic, "residual_rmse", 0.)
    elif change == "two_points":
        call(setitem, diagnostic, "n_points", 2)
    elif change == "no_dw":
        call(setitem, diagnostic, "durbin_watson", None)
    else:
        call(setitem, diagnostic, "durbin_watson", 0.)
    path.write_text(json.dumps(payload), encoding="utf-8")
    raises(ValueError, read_workspace, path)
