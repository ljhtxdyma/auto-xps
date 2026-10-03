"""Descriptive fit diagnostics in peak-normalized model units, without UI dependencies.

The residual sign is model minus observation. Serial diagnostics are undefined
when its largest absolute value is at most 1e-12 of the normalized signal peak.
These measurements describe a fit; they are not calibrated confidence measures.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BOUND_PARAMETERS = ("shift_eV", "sigma_eV", "amplitude", "bg0", "bg1")
NEGLIGIBLE_RESIDUAL = 1e-12
BOUND_RANGE_TOLERANCE = 1e-4


@dataclass(frozen=True)
class ParameterBoundHit:
    parameter: str
    side: str
    value: float
    lower: float
    upper: float
    tolerance: float


@dataclass(frozen=True)
class FitDiagnostics:
    n_points: int
    residual_rmse: float
    residual_lag1: float | None
    durbin_watson: float | None
    bound_hits: tuple[ParameterBoundHit, ...] = ()
    version: int = 1


def measure_fit_diagnostics(
    residual: np.ndarray, *, bound_hits: tuple[ParameterBoundHit, ...] = (),
) -> FitDiagnostics:
    """Measure only the supplied measured-window residual, never padded points.

    RMSE uses the input's peak-normalized units. Lag one is Pearson correlation
    of the two independently demeaned adjacent slices. Durbin-Watson uses the
    uncentered sum of squared residuals. Scaling before squaring avoids overflow.
    """
    values = _residual_array(residual)
    peak = float(np.max(np.abs(values)))
    scaled = values / peak if peak else values
    rmse = float(peak * np.sqrt(np.mean(scaled**2)))
    lag1, durbin_watson = _serial_diagnostics(values, peak)
    return FitDiagnostics(int(values.size), rmse, lag1, durbin_watson, tuple(bound_hits))


def _residual_array(residual: np.ndarray) -> np.ndarray:
    values = np.asarray(residual)
    if values.dtype.kind not in "iuf":
        raise ValueError("residual must contain real numeric values")
    if values.ndim != 1 or values.size == 0:
        raise ValueError("residual must be a nonempty one-dimensional array")
    values = values.astype(float)
    if not np.isfinite(values).all():
        raise ValueError("residual must contain only finite values")
    return values


def _serial_diagnostics(values: np.ndarray, peak: float) -> tuple[float | None, float | None]:
    if peak <= NEGLIGIBLE_RESIDUAL or values.size < 2:
        return None, None
    scaled = _binary_scaled(values)
    durbin_watson = float(np.sum(np.diff(scaled)**2) / np.sum(scaled**2))
    left = _centered_unit_vector(values[:-1])
    right = _centered_unit_vector(values[1:])
    if left is None or right is None:
        return None, durbin_watson
    lag1 = float(np.clip(np.dot(left, right), -1.0, 1.0))
    return lag1, durbin_watson


def _centered_unit_vector(values: np.ndarray) -> np.ndarray | None:
    if np.all(values == values[0]):
        return None
    # Binary scaling preserves adjacent floats, unlike division by an arbitrary
    # peak. Shift before taking the mean to retain near-constant variation.
    shifted = _binary_scaled(values)
    shifted -= shifted[0]
    centered = shifted - shifted.mean()
    centered /= np.max(np.abs(centered))
    return centered / np.linalg.norm(centered)


def _binary_scaled(values: np.ndarray) -> np.ndarray:
    """Rescale exactly where representable, with magnitude below one."""
    exponent = np.frexp(np.max(np.abs(values)))[1]
    with np.errstate(under="ignore"):
        return np.ldexp(values, -exponent)


def parameter_bound_hits(
    parameter: str, value: float, lower: float, upper: float,
) -> tuple[ParameterBoundHit, ...]:
    """Identify fixed continuous parameter limits within 1e-4 of their range.

    The caller supplies the actual optimizer bounds. Expression parameters and
    fractions are outside this diagnostic; unsupported parameter names reject.
    """
    if parameter not in BOUND_PARAMETERS:
        raise ValueError("unsupported diagnostic parameter")
    value, lower, upper = map(float, (value, lower, upper))
    _validate_bounds(value, lower, upper)
    tolerance = BOUND_RANGE_TOLERANCE * (upper - lower)
    if tolerance == 0:
        raise ValueError("parameter bound range must give a positive representable tolerance")
    return tuple(
        ParameterBoundHit(parameter, side, value, lower, upper, tolerance)
        for side, at_bound in (("lower", value - lower <= tolerance),
                               ("upper", upper - value <= tolerance))
        if at_bound
    )


def _validate_bounds(value: float, lower: float, upper: float) -> None:
    if not np.isfinite([value, lower, upper, upper - lower]).all():
        raise ValueError("parameter value and bound range must be finite")
    if lower >= upper or not lower <= value <= upper:
        raise ValueError("parameter value must be within an increasing bound range")
