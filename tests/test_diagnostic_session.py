"""Diagnostics survive a portable session; corrupt claims cannot become valid results."""
import copy
import json

import numpy as np
import pytest

from autoxps.core.fit_diagnostics import FitDiagnostics, ParameterBoundHit
from autoxps.core.model import XPSRegion
from autoxps.core.session import read_workspace, save_workspace
from autoxps.fit.refine import RefineResult
from contracts import call, raises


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
    return path, json.loads(path.read_text(encoding="utf-8")), diagnostics


def _result(loaded):
    return loaded["analyses"][id(loaded["regions"][0])]["refined"]


def test_diagnostics_roundtrip_and_resave(diagnostic_session):
    path, payload, expected = diagnostic_session
    loaded = call(read_workspace, path)
    actual = _result(loaded).diagnostics
    assert actual == expected
    assert actual is not expected
    assert isinstance(actual.bound_hits, tuple)
    call(save_workspace, path, loaded["regions"], loaded["analyses"], loaded["sources"], loaded["state"])
    assert json.loads(path.read_text(encoding="utf-8")) == payload


@pytest.mark.parametrize("omit", [False, True])
def test_historical_session_does_not_invent_diagnostics(diagnostic_session, omit):
    path, payload, _ = diagnostic_session
    refined = payload["analyses"][0]["result"]["refined"]
    if omit:
        refined.pop("diagnostics")
    else:
        refined["diagnostics"] = None
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = call(read_workspace, path)
    assert _result(loaded).diagnostics is None
    call(save_workspace, path, loaded["regions"], loaded["analyses"], loaded["sources"], loaded["state"])
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert "diagnostics" not in saved["analyses"][0]["result"]["refined"]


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
    payload["analyses"][0]["result"]["refined"]["diagnostics"][field] = value
    path.write_text(json.dumps(payload), encoding="utf-8")
    raises(ValueError, read_workspace, path)


@pytest.mark.parametrize("field,value", [
    ("parameter", "f0"), ("parameter", []), ("side", "top"), ("side", {}),
    ("lower", 4.), ("upper", -4.), ("value", 3.1), ("value", 0.),
    ("tolerance", 0.), ("tolerance", .1), ("value", True), ("upper", "3"),
])
def test_invalid_bound_claims_rejected(diagnostic_session, field, value):
    path, payload, _ = diagnostic_session
    hit = payload["analyses"][0]["result"]["refined"]["diagnostics"]["bound_hits"][0]
    hit[field] = value
    path.write_text(json.dumps(payload), encoding="utf-8")
    raises(ValueError, read_workspace, path)


@pytest.mark.parametrize("corruption", ["extra", "missing", "hit_extra", "duplicate", "nan"])
def test_diagnostic_schema_is_strict(diagnostic_session, corruption):
    path, payload, _ = diagnostic_session
    diagnostic = payload["analyses"][0]["result"]["refined"]["diagnostics"]
    if corruption == "extra":
        diagnostic["confidence"] = .99
    elif corruption == "missing":
        diagnostic.pop("n_points")
    elif corruption == "hit_extra":
        diagnostic["bound_hits"][0]["accepted"] = True
    elif corruption == "duplicate":
        diagnostic["bound_hits"].append(copy.deepcopy(diagnostic["bound_hits"][0]))
    else:
        diagnostic["residual_rmse"] = float("nan")
    path.write_text(json.dumps(payload), encoding="utf-8")
    raises(ValueError, read_workspace, path)


def test_undefined_metrics_and_empty_bounds_are_valid(diagnostic_session):
    path, payload, _ = diagnostic_session
    diagnostic = payload["analyses"][0]["result"]["refined"]["diagnostics"]
    diagnostic.update(residual_rmse=0., residual_lag1=None, durbin_watson=None, bound_hits=[])
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert _result(call(read_workspace, path)).diagnostics == call(FitDiagnostics, 5, 0., None, None, ())


def test_corrupt_diagnostics_cannot_overwrite_existing_session(diagnostic_session):
    path, _, _ = diagnostic_session
    before = path.read_bytes()
    loaded = call(read_workspace, path)
    _result(loaded).diagnostics = call(FitDiagnostics, 5, -1., None, None, ())
    raises(ValueError, save_workspace, path, loaded["regions"], loaded["analyses"], loaded["sources"], loaded["state"])
    assert path.read_bytes() == before


@pytest.mark.parametrize("change", ["shift", "fwhm", "zero_rmse", "two_points", "no_dw", "constant"])
def test_contradictory_diagnostics_rejected(diagnostic_session, change):
    path, payload, _ = diagnostic_session
    refined = payload["analyses"][0]["result"]["refined"]
    diagnostic = refined["diagnostics"]
    if change == "shift":
        refined["shift_eV"] = 0.
    elif change == "fwhm":
        refined["sigma_eV"] = 1.
    elif change == "zero_rmse":
        diagnostic["residual_rmse"] = 0.
    elif change == "two_points":
        diagnostic["n_points"] = 2
    elif change == "no_dw":
        diagnostic["durbin_watson"] = None
    else:
        diagnostic["durbin_watson"] = 0.
    path.write_text(json.dumps(payload), encoding="utf-8")
    raises(ValueError, read_workspace, path)
