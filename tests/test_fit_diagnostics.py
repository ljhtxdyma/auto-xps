"""Analytical residual diagnostics and additive refinement integration."""
from dataclasses import FrozenInstanceError
import importlib
from types import SimpleNamespace

import numpy as np
import pytest

from autoxps.core.fit_diagnostics import (
    BOUND_PARAMETERS,
    FitDiagnostics,
    ParameterBoundHit,
    measure_fit_diagnostics,
    parameter_bound_hits,
)
from autoxps.core.model import XPSRegion
from autoxps.core.results import RAW_REFERENCE_BASIS
from autoxps.knowledge.library import ReferenceLibrary
from contracts import call, raises, require

refiner = importlib.import_module("autoxps.fit.refine")


def test_analytical_statistics_use_independent_centering_and_uncentered_dw():
    residual = np.array([.1, .2, .4, .3])
    original = residual.copy()
    result = call(measure_fit_diagnostics, residual)
    assert result == call(FitDiagnostics, 4, pytest.approx(np.sqrt(.075)),
                                    pytest.approx(np.sqrt(3 / 28)), pytest.approx(.2))
    assert type(result.residual_rmse) is type(result.residual_lag1) is float
    assert type(result.durbin_watson) is float and type(result.n_points) is int
    assert result.version == 1 and result.bound_hits == ()
    np.testing.assert_array_equal(residual, original)


@pytest.mark.parametrize("residual,rmse,lag1,dw", [
    ([0., 0., 0.], 0., None, None),
    ([1e-12, -1e-12, 1e-12], 1e-12, None, None),
    ([.3, .3, .3, .3], .3, None, 0.),
    ([.2, -.2, .2, -.2, .2, -.2], .2, -1., 10 / 3),
    ([.2], .2, None, None),
    ([.2, -.2], .2, None, 2.),
    ([1., 1., 2.], np.sqrt(2), None, 1 / 6),
    ([2., 1., 1.], np.sqrt(2), None, 1 / 6),
])
def test_zero_constant_alternating_and_short_residuals(residual, rmse, lag1, dw):
    result = call(measure_fit_diagnostics, np.array(residual))
    assert result.residual_rmse == pytest.approx(rmse)
    assert result.residual_lag1 == pytest.approx(lag1) if lag1 is not None else result.residual_lag1 is None
    assert result.durbin_watson == pytest.approx(dw) if dw is not None else result.durbin_watson is None


@pytest.mark.parametrize("scale", [1e-10, 1., 1e200, 1e307, -1e-10, -1., -1e200, -1e307])
def test_statistics_are_stable_above_negligible_threshold(scale):
    residual = np.array([1., 2., 4., 3.]) * scale
    with np.errstate(all="raise"):
        result = call(measure_fit_diagnostics, residual)
    assert result.residual_rmse == pytest.approx(abs(scale) * np.sqrt(7.5))
    assert result.residual_lag1 == pytest.approx(np.sqrt(3 / 28))
    assert result.durbin_watson == pytest.approx(.2)


def test_largest_finite_residual_is_measurable_without_overflow():
    peak = np.finfo(float).max
    with np.errstate(all="raise"):
        result = call(measure_fit_diagnostics, np.array([peak, -peak, peak]))
    assert result.residual_rmse == peak
    assert result.residual_lag1 == pytest.approx(-1.)
    assert result.durbin_watson == pytest.approx(8 / 3)


def test_adjacent_float_alternation_retains_perfect_negative_correlation():
    residual = np.array([1., np.nextafter(1., 2.), 1., np.nextafter(1., 2.)])
    with np.errstate(all="raise"):
        result = call(measure_fit_diagnostics, residual)
    assert result.residual_lag1 == pytest.approx(-1., abs=1e-15)
    assert result.durbin_watson == pytest.approx(3. * np.spacing(1.)**2 / 4., rel=1e-15, abs=0.)


@pytest.mark.parametrize("exponent", [-39, 0, 500, 1000])
@pytest.mark.parametrize("sign", [-1., 1.])
def test_near_constant_shape_survives_translation_and_binary_scaling(exponent, sign):
    # Both adjacent offset slices have mean 2, squared length 10 and dot -2.
    offsets = np.array([0., 1., 4., 2., 3., 0.])
    base = sign * np.ldexp(1.5, exponent)
    residual = base + np.spacing(abs(base)) * offsets
    with np.errstate(all="raise"):
        result = call(measure_fit_diagnostics, residual)
    assert result.residual_lag1 == pytest.approx(-.2, abs=1e-15)
    assert result.residual_rmse == pytest.approx(abs(base), rel=1e-15)
    canonical = sign * 1.5 + np.spacing(1.5) * offsets
    expected_dw = 24. * np.spacing(1.5)**2 / np.sum(canonical**2)
    assert result.durbin_watson == pytest.approx(expected_dw, rel=1e-14, abs=0.)


def test_translation_preserves_pearson_but_changes_uncentered_dw():
    offsets = np.array([0., 1., 4., 2., 3., 0.])
    original = call(measure_fit_diagnostics, offsets)
    translated = call(measure_fit_diagnostics, offsets + 1024.)
    assert translated.residual_lag1 == pytest.approx(original.residual_lag1, abs=1e-15)
    assert original.durbin_watson == pytest.approx(24. / 30.)
    assert translated.durbin_watson == pytest.approx(24. / np.sum((offsets + 1024.)**2))
    assert translated.durbin_watson < original.durbin_watson


def test_serial_threshold_depends_on_maximum_magnitude_not_variance():
    peak = np.nextafter(1e-12, np.inf)
    residual = np.array([peak, -peak, peak, -peak])
    result = call(measure_fit_diagnostics, residual)
    assert result.residual_lag1 == pytest.approx(-1.)
    assert result.durbin_watson == pytest.approx(3.)
    tiny = call(measure_fit_diagnostics, residual * 1e-200)
    assert tiny.residual_rmse > 0.
    assert tiny.residual_lag1 is tiny.durbin_watson is None


@pytest.mark.parametrize("residual", [
    None, [], 1., [[1., 2.]], [np.nan, 1.], [np.inf, 1.], [-np.inf, 1.],
    ["1", "2"], [1j, 2j], [True, False],
])
def test_missing_nonfinite_and_invalid_residuals_reject(residual):
    raises(ValueError, measure_fit_diagnostics, residual, match="residual")


@pytest.mark.parametrize("parameter", BOUND_PARAMETERS)
@pytest.mark.parametrize("value,side", [(-2., "lower"), (-1.9995, "lower"),
                                        (3., "upper"), (np.nextafter(2.9995, 3.), "upper")])
def test_bound_hits_use_actual_parameter_range(parameter, value, side):
    hits = call(parameter_bound_hits, parameter, value, -2., 3.)
    assert hits == (call(ParameterBoundHit, parameter, side, value, -2., 3., .0005),)
    for field in (hits[0].value, hits[0].lower, hits[0].upper, hits[0].tolerance):
        assert type(field) is float


@pytest.mark.parametrize("value", [0., -1.999, 2.999])
def test_interior_values_do_not_report_bound_hits(value):
    assert call(parameter_bound_hits, "shift_eV", value, -2., 3.) == ()


@pytest.mark.parametrize("side", ["lower", "upper"])
def test_narrow_offset_range_does_not_round_tolerance_outward(side):
    lower, upper = 1., 1. + 6000 * np.spacing(1.)
    value = np.nextafter(lower, upper) if side == "lower" else np.nextafter(upper, lower)
    distance = value - lower if side == "lower" else upper - value
    assert distance > (upper - lower) * 1e-4
    assert call(parameter_bound_hits, "shift_eV", value, lower, upper) == ()


def test_rounded_decimal_boundary_is_classified_by_actual_distance():
    assert 3. - 2.9995 > .0005
    assert call(parameter_bound_hits, "shift_eV", 2.9995, -2., 3.) == ()


@pytest.mark.parametrize("upper", [1e-319, np.finfo(float).tiny, 1e300])
def test_bound_tolerance_remains_positive_and_relative_at_extreme_ranges(upper):
    for value, side in ((0., "lower"), (upper, "upper")):
        hits = call(parameter_bound_hits, "bg0", value, 0., upper)
        require(len(hits) == 1, "值恰在一端时应只报一个边界命中")  # 两端都报时按断言报出，不是解包的 ValueError
        hit = hits[0]
        assert hit.side == side
        assert hit.tolerance == upper * 1e-4 and hit.tolerance > 0.
    assert call(parameter_bound_hits, "bg0", upper / 2., 0., upper) == ()


def test_bound_range_with_unrepresentable_tolerance_rejects():
    raises(ValueError, parameter_bound_hits,
           "bg0", 0., 0., np.nextafter(0., 1.),
           match="positive representable tolerance")


@pytest.mark.parametrize("parameter,value,lower,upper", [
    ("f0", 0., 0., 1.), ("f_last", 1., 0., 1.),
    ("shift_eV", np.nan, -1., 1.), ("shift_eV", 0., -np.inf, 1.),
    ("shift_eV", 0., -1., np.inf), ("shift_eV", 0., -1e308, 1e308),
    ("shift_eV", 1., 1., 1.), ("shift_eV", 1., 2., 0.),
    ("shift_eV", 2., -1., 1.), ("shift_eV", -2., -1., 1.),
])
def test_invalid_bound_parameters_reject(parameter, value, lower, upper):
    raises(ValueError, parameter_bound_hits, parameter, value, lower, upper)


def test_diagnostic_dtos_are_frozen_and_hits_remain_a_tuple():
    hits = call(parameter_bound_hits, "bg0", 0., 0., .4)
    require(len(hits) == 1, "值恰在下限时应只报一个边界命中")  # 没有命中或命中多于一个时按断言报出，不是 IndexError
    hit = hits[0]
    result = call(measure_fit_diagnostics, np.array([.1, .2]), bound_hits=(hit,))
    assert result.bound_hits == (hit,)
    raises(FrozenInstanceError, setattr, result, "n_points", 9)
    raises(FrozenInstanceError, setattr, hit, "value", .2)


def test_refinement_bound_hits_exclude_fractions_and_expressions():
    params = call(refiner._build_params, 2, np.array([.5, .5]), 3.)
    params["shift_eV"].set(value=1., min=-2., max=1.)
    params["sigma_eV"].set(value=0., min=0., max=4.)
    params["bg0"].set(value=0.)
    params["bg1"].set(expr="0.1")
    params["f0"].set(value=0.)
    hits = call(refiner._refinement_bound_hits, params)
    assert [(hit.parameter, hit.side) for hit in hits] == [
        ("shift_eV", "upper"), ("sigma_eV", "lower"), ("bg0", "lower"),
    ]
    assert hits[0].upper == 1. and hits[0].tolerance == pytest.approx(.0003)
    assert hits[1].upper == 4. and hits[1].tolerance == pytest.approx(.0004)


def test_legacy_refine_result_construction_has_no_diagnostics():
    result = call(refiner.RefineResult, ["one"], np.array([1.]), 0., 0., 1.,
                                  np.ones(3), np.arange(3))
    assert result.diagnostics is None


def test_refine_measures_masked_model_residual_without_changing_prior_outputs(monkeypatch):
    grid = np.linspace(0., 10., 100)
    counts = 1. + np.exp(-((grid - 5.) / 2.)**2)
    region = call(XPSRegion, "measured", grid[20:80], 100. * counts[20:80])
    library = call(ReferenceLibrary, {"one": call(XPSRegion, "one", grid, counts)})
    params = call(refiner._build_params, 1, np.array([1.]), 3.)
    params["shift_eV"].set(value=.2)
    params["sigma_eV"].set(value=.5)
    params["bg0"].set(value=.4)
    optimizer_residual = np.full(60, .02)
    out = SimpleNamespace(params=params, residual=optimizer_residual)
    monkeypatch.setattr(refiner, "_minimize_refinement", lambda *args: out)
    original_stack = refiner._phase_stack
    measured_residuals = []

    def model_with_unmeasured_outliers(*args):
        model = original_stack(*args)
        model[:20] = 1e200
        model[80:] = -1e200
        return model

    def capture_measurement(residual, **kwargs):
        measured_residuals.append(residual.copy())
        return measure_fit_diagnostics(residual, **kwargs)

    monkeypatch.setattr(refiner, "_phase_stack", model_with_unmeasured_outliers)
    monkeypatch.setattr(refiner, "measure_fit_diagnostics", capture_measurement)
    result = call(refiner.refine, region, library)
    require(result is not None, "精修应返回结果")
    y = region.resample_onto(grid).counts
    y_norm = y / y.max()
    mask = (grid >= region.be[0]) & (grid <= region.be[-1])
    expected = (result.model_curve - y_norm)[mask]
    np.testing.assert_array_equal(measured_residuals, [expected])
    assert result.diagnostics.n_points == 60
    assert result.diagnostics.residual_rmse == pytest.approx(np.sqrt(np.mean(expected**2)))
    assert [(hit.parameter, hit.side) for hit in result.diagnostics.bound_hits] == [("bg0", "upper")]
    assert result.r_squared == 1. - np.sum(optimizer_residual**2) / np.sum((y_norm[mask] - y_norm[mask].mean())**2)
    assert result.shift_eV == .2 and result.sigma_eV == .5
    assert result.normalization_peak == y.max() and result.fraction_basis == RAW_REFERENCE_BASIS
    np.testing.assert_array_equal(result.fractions, [1.])
    np.testing.assert_array_equal(result.grid, grid)
    expected_phases = call(refiner._phase_curves, params, counts[None, :] / counts.max(),
                                          grid[1] - grid[0], np.array([1.]), ["one"])
    np.testing.assert_array_equal(result.phase_curves[0][1], expected_phases[0][1])
    np.testing.assert_array_equal(result.model_curve, model_with_unmeasured_outliers(
        params, np.linspace(0., 1., 100), expected_phases))
