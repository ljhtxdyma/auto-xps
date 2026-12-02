"""真实优化器回归：普通尺度保留直接换基精度，极端尺度安全回退。"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autoxps.core.importers import sniff_and_import
from autoxps.core.model import XPSRegion
from autoxps.core.results import RAW_REFERENCE_BASIS
from autoxps.knowledge.library import ReferenceLibrary
from contracts import call

refiner = importlib.import_module("autoxps.fit.refine")
ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "data" / "refine_numerical"


def measured_case(case_id):
    provenance = json.loads((FIXTURES / "provenance.json").read_text(encoding="utf-8"))
    seed = provenance["cnn_initializations"][case_id]
    if case_id == "reference/Cu2p/Cu2O":
        library = call(ReferenceLibrary.load, ROOT / "data/references-cu2p")
        region = call(sniff_and_import, ROOT / "data/references-cu2p/Cu2p_Cu2O.txt")[0]
    else:
        library = call(ReferenceLibrary.load, ROOT / "data/references")
        with np.load(FIXTURES / "co3o4-window.npz", allow_pickle=False) as data:
            region = call(XPSRegion, "Co3O4", data["be"].copy(), data["counts"].copy())
    assert library.phase_names == seed["phases"]
    return region, library, np.array(seed["fractions"])


def test_measured_fixture_identity_and_recorded_cnn_seeds():
    metadata = json.loads((FIXTURES / "provenance.json").read_text(encoding="utf-8"))
    path = FIXTURES / metadata["fixture_file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata["fixture_sha256"]
    assert metadata["source_sha256"] == "3d7911a18e4f220b441d2207e010fac744934d317b36781b2080e7615ade29a4"
    assert metadata["block_index"] == 26
    assert metadata["requested_be_window_eV"] == [765., 815.]
    with np.load(path, allow_pickle=False) as data:
        assert data["be"].shape == data["counts"].shape == (500,)
        np.testing.assert_array_equal(data["be"][[0, -1]], metadata["actual_be_window_eV"])
        assert np.isfinite(data["counts"]).all() and np.all(data["counts"] >= 0)
        assert np.all(np.diff(data["be"]) > 0)
    expected = {"reference/Cu2p/Cu2O": [0.40888386964797974, 0.4841395318508148, 0.10697658360004425],
                "standard/Co3O4/Co2p": [0.22362807393074036, 0.7458189725875854, 0.03055291809141636]}
    for case_id, initial in expected.items():
        assert metadata["cnn_initializations"][case_id]["fractions"] == initial


@pytest.mark.parametrize("case_id,expected_phase,min_r2,min_fraction", [
    ("reference/Cu2p/Cu2O", "Cu2O", .98, .90),
    ("standard/Co3O4/Co2p", "Co3O4", .95, .85),
])
def test_actual_optimizer_converges_from_recorded_failed_initializations(
        case_id, expected_phase, min_r2, min_fraction, monkeypatch):
    region, library, initial = measured_case(case_id)
    original = refiner.lmfit.minimize
    runs = []

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        runs.append(result)
        return result

    monkeypatch.setattr(refiner.lmfit, "minimize", capture)
    fitted = call(refiner.refine, region, library, init_fractions=initial)
    assert fitted is not None, [(r.success, r.aborted, r.nfev, r.message) for r in runs]
    assert len(runs) == 1 and runs[0].success and not runs[0].aborted
    assert fitted.fraction_basis == RAW_REFERENCE_BASIS
    assert fitted.r_squared >= min_r2
    coefficients = dict(zip(fitted.phases, fitted.fractions, strict=True))
    assert max(coefficients, key=coefficients.get) == expected_phase
    assert coefficients[expected_phase] >= min_fraction
    assert np.isfinite(fitted.model_curve).all()
    assert fitted.fractions.sum() == pytest.approx(1.)
    assert fitted.fwhm_eV == fitted.sigma_eV


def test_aborted_optimizer_remains_none(monkeypatch):
    region, library, initial = measured_case("reference/Cu2p/Cu2O")
    monkeypatch.setattr(refiner.lmfit, "minimize",
                        lambda *args, **kwargs: SimpleNamespace(success=False, aborted=True))
    assert call(refiner.refine, region, library, initial) is None


@pytest.mark.parametrize("case_id", ["reference/Cu2p/Cu2O", "standard/Co3O4/Co2p"])
def test_ordinary_scale_keeps_direct_precision_in_both_directions(case_id, monkeypatch):
    _, library, weights = measured_case(case_id)
    peaks = library.matrix().max(axis=1)

    def unexpected_log_fallback(*args):
        raise AssertionError("Ordinary scales must not take the log/exp path")

    monkeypatch.setattr(refiner, "_reweight_fractions", unexpected_log_fallback)
    forward = weights * peaks
    inverse = weights / peaks
    np.testing.assert_array_equal(call(refiner._initial_peak_fractions, weights, peaks, 3.),
                                  forward / forward.sum())
    np.testing.assert_array_equal(call(refiner._raw_reference_fractions, weights, peaks),
                                  inverse / inverse.sum())


@pytest.mark.parametrize("inverse,weights,peaks,expected", [
    (False, [1e-200, 2e-200], [1e-200, 1e-200], [1/3, 2/3]),  # products underflow to zero
    (True, [1e-200, 2e-200], [1e200, 1e200], [1/3, 2/3]),    # quotients underflow to zero
    (True, [.25, .75], [1e-310, 1e-310], [.25, .75]),         # quotients overflow
    (False, [.8, .8], [1.7e308, 1.7e308], [.5, .5]),          # sum overflows
    (False, [.5, .5], [1e-323, 1.5e-323], [.4, .6]),          # nonzero subnormals lose ratio precision
    (True, [1e-15, 1e-15], [1e308, 1.5e308], [.6, .4]),
    (False, [.5, .5], [1e-308, 1e308], [0., 1.]),             # normalization underflows
    (True, [.5, .5], [1e308, 1e-308], [0., 1.]),
    (False, [0., 1e-200, 2e-200], [1., 1e-200, 1e-200], [0., 1/3, 2/3]),
    (True, [0., 1e-200, 2e-200], [1., 1e200, 1e200], [0., 1/3, 2/3]),
])
def test_extreme_intermediate_values_use_stable_fallback(inverse, weights, peaks, expected, monkeypatch):
    fallback = refiner._reweight_fractions
    calls = []

    def capture(*args):
        calls.append(args)
        return fallback(*args)

    monkeypatch.setattr(refiner, "_reweight_fractions", capture)
    weights, peaks = np.array(weights), np.array(peaks)
    actual = (call(refiner._raw_reference_fractions, weights, peaks) if inverse
              else call(refiner._initial_peak_fractions, weights, peaks, 3.))
    assert len(calls) == 1
    assert np.isfinite(actual).all() and actual.sum() == pytest.approx(1.)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)
    np.testing.assert_array_equal(actual[weights == 0], 0.)
