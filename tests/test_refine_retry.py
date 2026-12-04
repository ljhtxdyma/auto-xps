"""预算耗尽的有限重试；真实 float64 回归与取消/异常路径分开核验。"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import lmfit
import numpy as np
import pytest

from autoxps.core.model import XPSRegion
from autoxps.core.results import RAW_REFERENCE_BASIS
from autoxps.knowledge.library import ReferenceLibrary
from contracts import call, raises

refiner = importlib.import_module("autoxps.fit.refine")
ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "data/refine_numerical"


def float64_case():
    meta = json.loads((FIXTURES / "co3o4-float64-provenance.json").read_text(encoding="utf-8"))
    with np.load(FIXTURES / meta["fixture_file"], allow_pickle=False) as data:
        region = call(XPSRegion, "Co3O4", data["be"].copy(), data["counts"].copy())
    library = call(ReferenceLibrary.load, ROOT / "data/references")
    assert library.phase_names == meta["cnn_initialization"]["phases"]
    return region, library, np.array(meta["cnn_initialization"]["fractions"])


def test_float64_fixture_identity_and_historical_fixture_preserved():
    meta = json.loads((FIXTURES / "co3o4-float64-provenance.json").read_text(encoding="utf-8"))
    assert meta["fixture_sha256"] == hashlib.sha256((FIXTURES / meta["fixture_file"]).read_bytes()).hexdigest()
    assert meta["source_sha256"] == "3d7911a18e4f220b441d2207e010fac744934d317b36781b2080e7615ade29a4"
    assert meta["block_index"] == 26 and meta["original_axis"] == "kinetic energy"
    assert meta["hv_eV"] == 1486.61 and meta["requested_be_window_eV"] == [765., 815.]
    # 文本换行可能随 Git checkout 改变；旧文本的语义由原回归测试固定。
    historical = "co3o4-window.npz"
    assert hashlib.sha256((FIXTURES / historical).read_bytes()).hexdigest() == meta["historical_fixture_preserved"][historical]
    region, _, initial = float64_case()
    assert region.be.dtype == region.counts.dtype == np.dtype("float64")
    assert region.be.shape == region.counts.shape == (500,)
    np.testing.assert_array_equal(region.be[[0, -1]], meta["actual_be_window_eV"])
    np.testing.assert_array_equal(region.counts[[0, 249, 499]], [1716.5, 4642.52, 4367.66])
    assert not np.array_equal(region.counts, region.counts.astype(np.float32).astype(np.float64))
    assert np.isfinite(region.counts).all() and np.all(region.counts >= 0)
    assert np.all(np.diff(region.be) > 0)
    np.testing.assert_array_equal(initial, [0.22362804412841797, 0.745819091796875, 0.030552903190255165])


def test_real_float64_co3o4_recovers_after_primary_budget_exhaustion(monkeypatch):
    region, library, initial = float64_case()
    original = refiner.lmfit.minimize
    runs, inputs = [], []

    def capture(residual, params, **kwargs):
        inputs.append((params.valuesdict().copy(), kwargs.copy()))
        result = original(residual, params, **kwargs)
        runs.append(result)
        return result

    monkeypatch.setattr(refiner.lmfit, "minimize", capture)
    fitted = call(refiner.refine, region, library, initial)
    assert len(runs) == 2, [(r.method, r.success, r.aborted, r.nfev) for r in runs]
    assert inputs[0][0] == inputs[1][0]  # 原初值，非耗尽时停留的参数。
    assert inputs[0][1] == {"method": "leastsq", "max_nfev": 16000}
    assert inputs[1][1] == {"method": "least_squares", "max_nfev": 2000}
    assert not runs[0].success and runs[0].aborted and runs[0].nfev == 16000
    assert runs[0].call_kws["maxfev"] == 32000
    assert runs[1].success and not runs[1].aborted and 0 < runs[1].nfev <= 2000
    assert fitted is not None and fitted.fraction_basis == RAW_REFERENCE_BASIS
    assert fitted.r_squared >= .95
    coefficients = dict(zip(fitted.phases, fitted.fractions, strict=True))
    assert max(coefficients, key=coefficients.get) == "Co3O4"
    assert coefficients["Co3O4"] >= .85
    assert np.isfinite(fitted.model_curve).all() and np.isfinite(fitted.fractions).all()
    assert fitted.fractions.sum() == pytest.approx(1.)


@pytest.fixture
def small_problem():
    params = lmfit.Parameters()
    params.add("x", value=.25, min=0., max=1.)
    params.add("fixed", value=2., vary=False)
    params.add("derived", expr="2*x")
    return lambda p: np.array([p["x"].value - .5]), params


def budget_abort(budget=4000, **changes):
    fields = dict(success=False, aborted=True, method="leastsq", nfev=budget,
                  call_kws={"maxfev": 2 * budget}, message="Tolerance seems to be too small.")
    fields.update(changes)
    return SimpleNamespace(**fields)


def test_successful_primary_uses_unchanged_solver_defaults_once(small_problem, monkeypatch):
    residual, params = small_problem
    successful = SimpleNamespace(success=True)  # 支持已有 fake 的无 aborted 返回。
    calls = []

    def minimize(function, initial, **kwargs):
        calls.append(kwargs)
        assert function is residual and initial is params
        return successful

    monkeypatch.setattr(refiner.lmfit, "minimize", minimize)
    assert call(refiner._minimize_refinement, residual, params, None) is successful
    assert calls == [{"method": "leastsq", "max_nfev": 4000}]
    assert params["x"].value == .25


def test_budget_retry_uses_fresh_parameters_and_runs_at_most_once(small_problem, monkeypatch):
    residual, params = small_problem
    successful = SimpleNamespace(success=True, aborted=False)
    calls = []

    def minimize(function, initial, **kwargs):
        calls.append(kwargs)
        assert function is residual
        if len(calls) == 1:
            initial["x"].set(value=.99, min=.9)
            return budget_abort(message="Budget reached; do not classify by English message")
        assert initial is not params
        assert initial["x"].value == .25 and initial["x"].min == 0.
        assert initial["derived"].expr == "2*x" and not initial["fixed"].vary
        return successful

    monkeypatch.setattr(refiner.lmfit, "minimize", minimize)
    assert call(refiner._minimize_refinement, residual, params, None) is successful
    assert calls == [{"method": "leastsq", "max_nfev": 4000},
                     {"method": "least_squares", "max_nfev": 2000}]


@pytest.mark.parametrize("out", [
    SimpleNamespace(success=False),
    SimpleNamespace(success=False, aborted=True),
    budget_abort(aborted=False),
    budget_abort(method="least_squares"),
    budget_abort(nfev=3999),
    budget_abort(nfev=4001),
    budget_abort(call_kws={"maxfev": 8001}),
    budget_abort(call_kws={}),
    budget_abort(call_kws=None),
])
def test_nonbudget_or_unknown_failure_does_not_retry(small_problem, monkeypatch, out):
    residual, params = small_problem
    calls = []

    def minimize(*args, **kwargs):
        calls.append(kwargs)
        return out

    monkeypatch.setattr(refiner.lmfit, "minimize", minimize)
    assert call(refiner._minimize_refinement, residual, params, None) is None
    assert len(calls) == 1


@pytest.mark.parametrize("failed_call", [1, 2])
@pytest.mark.parametrize("error", [ValueError, lmfit.MinimizerException])
def test_expected_optimizer_errors_do_not_retry_further(small_problem, monkeypatch, failed_call, error):
    residual, params = small_problem
    calls = []

    def minimize(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == failed_call:
            raise error("deliberate optimizer failure")
        return budget_abort()

    monkeypatch.setattr(refiner.lmfit, "minimize", minimize)
    assert call(refiner._minimize_refinement, residual, params, None) is None
    assert len(calls) == failed_call


@pytest.mark.parametrize("out", [SimpleNamespace(success=False),
                                SimpleNamespace(success=True, aborted=True), budget_abort(2000)])
def test_unsuccessful_retry_returns_none_without_third_attempt(small_problem, monkeypatch, out):
    residual, params = small_problem
    calls = []

    def minimize(*args, **kwargs):
        calls.append(kwargs)
        return budget_abort() if len(calls) == 1 else out

    monkeypatch.setattr(refiner.lmfit, "minimize", minimize)
    assert call(refiner._minimize_refinement, residual, params, None) is None
    assert len(calls) == 2


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize("failed_call", [1, 2])
def test_unexpected_error_or_interrupt_propagates_without_retry(small_problem, monkeypatch, error, failed_call):
    residual, params = small_problem
    calls = []

    def minimize(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == failed_call:
            raise error("not an optimizer convergence failure")
        return budget_abort()

    monkeypatch.setattr(refiner.lmfit, "minimize", minimize)
    raises(error, refiner._minimize_refinement, residual, params, None)
    assert len(calls) == failed_call


@pytest.mark.parametrize("cancel_before_primary", [False, True])
def test_cancellation_at_boundary_prevents_next_optimizer(small_problem, monkeypatch, cancel_before_primary):
    residual, params = small_problem
    cancelled = [cancel_before_primary]
    calls = []

    def minimize(*args, **kwargs):
        calls.append(kwargs)
        cancelled[0] = True
        return budget_abort()

    monkeypatch.setattr(refiner.lmfit, "minimize", minimize)
    assert call(refiner._minimize_refinement, residual, params, lambda: cancelled[0]) is None
    assert len(calls) == (0 if cancel_before_primary else 1)


def test_worker_passes_live_cancellation_predicate(monkeypatch):
    from autoxps.gui import workers

    region, library, initial = float64_case()
    worker = call(workers.AnalysisWorker, SimpleNamespace(library=library), region)
    cancellation = [False]
    predicate = lambda: cancellation[0]
    monkeypatch.setattr(worker, "isInterruptionRequested", predicate)
    result = object()

    def capture(received_region, received_library, *, init_fractions, max_shift, cancel_requested):
        assert received_region is region and received_library is library
        assert init_fractions is initial and cancel_requested is predicate
        assert max_shift == 3.0  # 界面分析显式传入漂移范围；变换链记录的正是这个值
        assert not cancel_requested()
        cancellation[0] = True
        assert cancel_requested()
        return result

    monkeypatch.setattr(workers, "refine", capture)
    assert call(worker._safe_refine, initial) is result
