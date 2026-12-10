"""Shared, fail-closed acceptance checks; evidence contains hashes and metrics only."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from autoxps.core.results import RAW_REFERENCE_BASIS, refined_fraction_basis

SEED = 0
MIN_R2 = 0.95
MAX_FRACTION_ERROR = 0.15
SUM_TOLERANCE = 1e-6


def require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def seed_cpu() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def asset_manifest(paths) -> tuple[list[dict], list[str]]:
    records, errors = [], []
    for path in sorted({Path(p).resolve() for p in paths}):
        if path.is_dir():
            children = sorted(path.rglob("*.VGD"))
            child_records, child_errors = asset_manifest(children)
            records.extend(child_records)
            errors.extend(child_errors)
            if not children:
                errors.append(f"No VGD input files: {path}")
            continue
        record = {"path": str(path), "sha256": None}
        try:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            record.update(sha256=digest.hexdigest(), bytes=path.stat().st_size)
        except OSError as exc:
            record["error"] = str(exc)
            errors.append(f"Input unavailable: {path}: {exc}")
        records.append(record)
    return records, errors


def new_report(name: str, paths) -> dict:
    assets, errors = asset_manifest(paths)
    return {
        "schema_version": 1, "suite": name,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": {"python": platform.python_version(), "device": "cpu", "seed": SEED,
                    "torch_threads": 1, "mc_samples": 20,
                    "versions": {p: importlib.metadata.version(p)
                                 for p in ("numpy", "torch", "scipy", "lmfit")}},
        "thresholds": {"min_r_squared": MIN_R2, "max_fraction_error": MAX_FRACTION_ERROR,
                       "fraction_sum_tolerance": SUM_TOLERANCE,
                       "interpretation": "Engineering evaluation; human fits are not certified truth"},
        "assets": assets, "errors": errors, "cases": [],
    }


def run_case(case: dict, operation) -> dict:
    result = dict(case, errors=[])
    try:
        seed_cpu()
        detail = operation()
        require(isinstance(detail, dict), "Case must return structured evidence")
        result.update(detail)
        require(not contains_nonfinite(result), "Nonfinite case evidence")
    except Exception as exc:  # Preserve every expected case after any individual failure.
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["status"] = "fail" if result["errors"] else "pass"
    print(f"[{result['status'].upper()}] {result['id']}: {'; '.join(result['errors']) or 'contracts satisfied'}")
    return result


def finite_vector(values, name: str, size: int | None = None) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    require(array.ndim == 1 and array.size > 0, f"{name}: expected a nonempty vector")
    require(np.isfinite(array).all(), f"{name}: nonfinite values")
    require(size is None or len(array) == size, f"{name}: unexpected vector length")
    return array


def fraction_map(phases, values) -> dict[str, float]:
    require(bool(phases) and len(phases) == len(set(phases)), "Invalid or duplicate phase labels")
    array = finite_vector(values, "fractions", len(phases))
    require(np.all((array >= 0) & (array <= 1)), "Fractions outside [0, 1]")
    require(abs(float(array.sum()) - 1.0) <= SUM_TOLERANCE, "Fractions do not sum to one")
    return dict(zip(phases, map(float, array)))


def region_metrics(region) -> dict:
    be = finite_vector(region.be, "binding energy")
    counts = finite_vector(region.counts, "counts", len(be))
    require(len(be) >= 2 and np.all(np.diff(be) > 0), "Energy must be strictly increasing")
    require(np.all(counts >= 0), "Negative counts")
    return {"region": region.name, "n_points": len(be),
            "be_range_eV": [float(be[0]), float(be[-1])],
            "peak_counts": float(counts.max()),
            "source": str(region.meta.get("source_path") or region.meta.get("source", ""))}


def cnn_metrics(cnn: dict, phases) -> dict:
    require(cnn["phases"] == phases, "CNN phase labels mismatch")
    fractions = fraction_map(phases, cnn["fractions"])
    std = finite_vector(cnn["std"], "CNN standard deviation", len(phases))
    require(np.all(std >= 0), "Negative CNN standard deviation")
    grid = finite_vector(cnn["grid"], "CNN grid")
    require(np.all(np.diff(grid) > 0), "CNN grid must increase")
    finite_vector(cnn["spectrum"], "CNN normalized spectrum", len(grid))
    return {"fractions": fractions, "mc_dropout_std": dict(zip(phases, map(float, std))),
            "uncertainty_note": "MC-Dropout sampling spread; not refined confidence intervals"}


def fit_metrics(refined, phases, comparison: dict | None = None) -> dict:
    require(refined is not None, "Refinement returned None")
    basis = refined_fraction_basis(refined)
    require(basis == RAW_REFERENCE_BASIS, "New acceptance requires raw_reference fraction basis")
    require(refined.phases == phases, "Refined phase labels mismatch")
    fractions = fraction_map(phases, refined.fractions)
    grid = finite_vector(refined.grid, "refined grid")
    require(np.all(np.diff(grid) > 0), "Refined grid must increase")
    finite_vector(refined.model_curve, "model curve", len(grid))
    if refined.phase_curves is not None:
        require([phase for phase, _ in refined.phase_curves] == phases, "Phase curve labels mismatch")
        for phase, curve in refined.phase_curves:
            finite_vector(curve, f"Phase curve {phase}", len(grid))
    scalars = finite_vector([refined.r_squared, refined.shift_eV, refined.sigma_eV,
                             refined.normalization_peak], "refined metrics", 4)
    require(scalars[0] <= 1.0 + 1e-10, "R squared exceeds one")
    require(abs(scalars[1]) <= 3.0 + 1e-10, "Shift outside configured bounds")
    require(0 <= scalars[2] <= 2.0 + 1e-10 and scalars[3] > 0, "Invalid broadening or normalization")
    fwhm = float(finite_vector([refined.fwhm_eV], "FWHM", 1)[0])
    require(fwhm == scalars[2], "FWHM differs from legacy sigma_eV value")
    errors = []
    if refined.r_squared < MIN_R2:
        errors.append(f"R squared {refined.r_squared:.6g} < {MIN_R2}")
    result = {"refined": {"fractions": fractions, "r_squared": float(scalars[0]),
                          "shift_eV": float(scalars[1]), "sigma_eV": float(scalars[2]),
                          "fwhm_eV": fwhm, "fraction_basis": basis,
                          "broadening_definition": "Gaussian FWHM; sigma_eV is a legacy field name",
                          "normalization_peak": float(scalars[3]), "uncertainty": None,
                          "diagnostics": fit_diagnostic_metrics(getattr(refined, "diagnostics", None), len(grid))},
              "errors": errors}
    if comparison is not None:
        result.update(comparison_metrics(fractions, comparison, errors))
    return result


def fit_diagnostic_metrics(diagnostics, grid_size: int) -> dict | None:
    """拟合诊断是描述性证据；结果对象没有诊断时记 None，不从曲线推算。"""
    if diagnostics is None:
        return None
    require(type(diagnostics.n_points) is int and 2 <= diagnostics.n_points <= grid_size,
            "Fit diagnostics point count outside the refined grid")
    rmse = float(finite_vector([diagnostics.residual_rmse], "fit residual RMSE", 1)[0])
    require(rmse >= 0, "Negative fit residual RMSE")
    serial = {}
    for name in ("residual_lag1", "durbin_watson"):
        value = getattr(diagnostics, name)
        serial[name] = None if value is None else float(finite_vector([value], name, 1)[0])
    hits = []
    for hit in diagnostics.bound_hits:
        values = finite_vector([hit.value, hit.lower, hit.upper, hit.tolerance], f"bound hit {hit.parameter}", 4)
        hits.append({"parameter": hit.parameter, "side": hit.side, "value": float(values[0]),
                     "lower": float(values[1]), "upper": float(values[2]), "tolerance": float(values[3])})
    return {"n_points": diagnostics.n_points, "residual_rmse": rmse, **serial, "bound_hits": hits,
            "note": "Descriptive fit diagnostics; not significance tests or refined confidence intervals"}


def comparison_metrics(fractions: dict, comparison: dict, errors: list) -> dict:
    require(set(comparison) <= set(fractions), "Unknown comparison phase")
    comparison = fraction_map(list(fractions), [comparison.get(p, 0.0) for p in fractions])
    differences = {p: abs(fractions[p] - comparison[p]) for p in fractions}
    worst = max(differences.values())
    if worst > MAX_FRACTION_ERROR + 1e-12:
        errors.append(f"Maximum fraction error {worst:.6g} > {MAX_FRACTION_ERROR}")
    expected = next((p for p, value in comparison.items() if value == 1.0), None)
    if expected and max(fractions, key=fractions.get) != expected:
        errors.append(f"Expected phase {expected}, got {max(fractions, key=fractions.get)}")
    return {"comparison_fractions": comparison, "fraction_absolute_errors": differences,
            "max_fraction_error": worst, "phase_mae": float(np.mean(list(differences.values())))}


def evaluate_model(region, predictor, comparison=None) -> dict:
    from autoxps.fit.refine import refine

    result = {"input": region_metrics(region), "errors": []}
    try:
        require(all(p.device.type == "cpu" for p in predictor.model.parameters()), "Model must run on CPU")
        torch.manual_seed(SEED)
        cnn = predictor.predict(region, n_mc=20)
        result["cnn"] = cnn_metrics(cnn, predictor.phases)
        refined = refine(region, predictor.library, init_fractions=cnn["fractions"])
        result.update(fit_metrics(refined, predictor.phases, comparison))
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    return result


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def contains_nonfinite(value) -> bool:
    if isinstance(value, dict):
        return any(contains_nonfinite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(contains_nonfinite(item) for item in value)
    if isinstance(value, np.ndarray):
        return not np.isfinite(value).all()
    return isinstance(value, (float, np.floating)) and not np.isfinite(value)


def finish_report(report: dict, output: Path) -> int:
    rows = report["cases"]
    if not rows:
        report["errors"].append("No acceptance cases were executed")
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        report["errors"].append("Duplicate acceptance case IDs")
    report["groups"] = {group: dict(Counter(row["status"] for row in rows if row["group"] == group))
                        for group in sorted({row["group"] for row in rows})}
    for group, summary in report["groups"].items():
        if group == "functional_acceptance":
            continue  # Repeated functional cases are not a scientific accuracy dataset.
        differences = [value for row in rows if row["group"] == group
                       for value in row.get("fraction_absolute_errors", {}).values()]
        summary["evaluated_phase_components"] = len(differences)
        summary["phase_mae"] = float(np.mean(differences)) if differences else None
        summary["max_fraction_error"] = max(differences) if differences else None
    failed = sum(row["status"] != "pass" for row in rows)
    report["summary"] = {"cases": len(rows), "passed": len(rows) - failed, "failed": failed}
    report["status"] = "fail" if failed or report["errors"] else "pass"
    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_json_safe(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(f"{report['status'].upper()}: {len(rows) - failed}/{len(rows)} cases; evidence: {output}")
    return int(report["status"] != "pass")
