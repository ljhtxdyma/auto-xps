"""A packaged executable must produce diagnostics, not just contain the module."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from autoxps.core.fit_diagnostics import FitDiagnostics
from autoxps.core.model import XPSRegion
from autoxps.runtime_probe import _check_diagnostics
from contracts import call, raises


def _case():
    region = call(XPSRegion, "probe", np.arange(3.), np.array([2., 4., 3.]))
    fitted = SimpleNamespace(grid=np.arange(-1., 4.), normalization_peak=4.,
                             model_curve=np.array([99., .6, .8, .8, 99.]),
                             diagnostics=call(FitDiagnostics, 3, np.sqrt(.0175), -1., .1525 / .0525))
    return fitted, region


def test_packaged_probe_checks_measured_window_and_records_diagnostics():
    fitted, region = _case()
    record = call(_check_diagnostics, fitted, region)
    assert record["n_points"] == 3
    assert record["residual_rmse"] == pytest.approx(np.sqrt(.0175))
    assert record["version"] == 1


@pytest.mark.parametrize("field,value", [
    ("version", 2), ("n_points", 5), ("residual_rmse", .5),
    ("residual_rmse", np.sqrt(.0175) + 1e-9),  # 与独立重算只差十亿分之一也算不符
    ("residual_rmse", np.nan), ("residual_lag1", np.nan), ("residual_lag1", -1.5), ("residual_lag1", 1.5),
    ("durbin_watson", 4.1), ("durbin_watson", -.1),
])
def test_packaged_probe_rejects_missing_or_inconsistent_metrics(field, value):
    fitted, region = _case()
    fitted.diagnostics = replace(fitted.diagnostics, **{field: value})
    raises(ValueError, _check_diagnostics, fitted, region)


def test_packaged_probe_accepts_serial_metrics_anywhere_inside_their_ranges():
    fitted, region = _case()
    fitted.diagnostics = replace(fitted.diagnostics, residual_lag1=-1., durbin_watson=0.)
    assert call(_check_diagnostics, fitted, region)["durbin_watson"] == 0
    fitted.diagnostics = replace(fitted.diagnostics, residual_lag1=1., durbin_watson=4.)
    assert call(_check_diagnostics, fitted, region)["residual_lag1"] == 1


def test_packaged_probe_cannot_accept_an_old_result_without_diagnostics():
    fitted, region = _case()
    del fitted.diagnostics
    raises(ValueError, _check_diagnostics, fitted, region, match="缺少精修诊断")


def test_packaged_probe_accepts_undefined_serial_metrics():
    fitted, region = _case()
    fitted.model_curve[1:4] = [.5, 1., .75]
    fitted.diagnostics = call(FitDiagnostics, 3, 0., None, None)
    assert call(_check_diagnostics, fitted, region)["residual_lag1"] is None
