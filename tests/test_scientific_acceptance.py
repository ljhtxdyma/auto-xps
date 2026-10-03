"""Acceptance scripts must fail closed and preserve every expected case."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import scientific_checks as checks  # noqa: E402
import validate_ex506 as ex506  # noqa: E402
import full_walkthrough as walkthrough  # noqa: E402


def fit(fractions=(0.95, 0.05), r2=0.99):
    return SimpleNamespace(
        phases=["A", "B"], fractions=np.array(fractions), r_squared=r2,
        shift_eV=0.0, sigma_eV=0.3, grid=np.linspace(1, 10, 100),
        model_curve=np.ones(100), normalization_peak=100.0, phase_curves=None,
        fraction_basis="raw_reference", fwhm_eV=0.3,
    )


@pytest.mark.parametrize("value", [[], [0.2, 0.2], [1.1, -0.1], [np.nan, 0.0]])
def test_fraction_contract_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        checks.fraction_map(["A", "B"], value)


def test_fit_thresholds_record_both_failures_without_losing_values():
    result = checks.fit_metrics(fit((0.4, 0.6), 0.1), ["A", "B"], {"A": 1.0})
    assert len(result["errors"]) == 3  # R2, fraction error, wrong expected phase
    assert result["refined"]["fractions"]["B"] == 0.6
    assert result["max_fraction_error"] == pytest.approx(0.6)


def test_wrong_phase_fails_even_with_perfect_r_squared():
    result = checks.fit_metrics(fit((0.0, 1.0), 1.0), ["A", "B"], {"A": 1.0})
    assert any("phase" in error for error in result["errors"])


@pytest.mark.parametrize("refined", [None, fit(r2=np.nan)])
def test_missing_or_nonfinite_refinement_fails(refined):
    with pytest.raises(ValueError):
        checks.fit_metrics(refined, ["A", "B"])


def test_passing_reference_requires_actual_numeric_thresholds():
    result = checks.fit_metrics(fit(), ["A", "B"], {"A": 1.0})
    assert result["errors"] == []
    assert result["max_fraction_error"] == pytest.approx(0.05)


def test_threshold_boundary_passes_without_rounding_away_excess():
    assert checks.fit_metrics(fit((0.85, 0.15), 0.95), ["A", "B"], {"A": 1.0})["errors"] == []
    assert checks.fit_metrics(fit((0.8499, 0.1501), 0.95), ["A", "B"], {"A": 1.0})["errors"]


def test_refined_evidence_records_raw_basis_and_unchanged_fwhm_alias():
    values = checks.fit_metrics(fit(), ["A", "B"])["refined"]
    assert values["fraction_basis"] == "raw_reference"
    assert values["fwhm_eV"] == values["sigma_eV"] == .3
    assert "legacy" in values["broadening_definition"]


@pytest.mark.parametrize("basis", ["peak_normalized_reference", "unknown", None, "absent"])
def test_acceptance_cannot_compare_legacy_or_unspecified_basis(basis):
    refined = fit()
    if basis == "absent":
        del refined.fraction_basis
    else:
        refined.fraction_basis = basis
    with pytest.raises(ValueError):
        checks.fit_metrics(refined, ["A", "B"], {"A": 1.0})


@pytest.mark.parametrize("fwhm", [np.nan, np.inf, .4])
def test_acceptance_rejects_nonfinite_or_reinterpreted_fwhm(fwhm):
    refined = fit()
    refined.fwhm_eV = fwhm
    with pytest.raises(ValueError, match="FWHM"):
        checks.fit_metrics(refined, ["A", "B"])


def test_missing_asset_is_failure_evidence(tmp_path):
    manifest, errors = checks.asset_manifest([tmp_path / "missing.pt"])
    assert manifest[0]["sha256"] is None
    assert errors


def test_exception_does_not_drop_later_cases_or_produce_success(tmp_path):
    def broken():
        raise RuntimeError("fit crashed")

    cases = [checks.run_case({"id": "first", "group": "test"}, broken),
             checks.run_case({"id": "second", "group": "test"}, lambda: {"value": 7})]
    report = checks.new_report("test", [])
    report["cases"] = cases
    output = tmp_path / "nested" / "result.json"
    assert checks.finish_report(report, output) == 1
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert [row["id"] for row in saved["cases"]] == ["first", "second"]
    assert saved["cases"][1]["status"] == "pass"
    assert "fit crashed" in saved["cases"][0]["errors"][0]


def test_empty_report_cannot_pass(tmp_path):
    report = checks.new_report("empty", [])
    assert checks.finish_report(report, tmp_path / "empty.json") == 1


def test_nonfinite_evidence_fails_and_is_saved_as_valid_json(tmp_path):
    report = checks.new_report("bad", [])
    report["cases"] = [checks.run_case({"id": "nan", "group": "test"}, lambda: {"value": np.nan})]
    output = tmp_path / "bad.json"
    assert checks.finish_report(report, output) == 1
    assert json.loads(output.read_text(encoding="utf-8"))["cases"][0]["value"] is None


def test_ex506_manifest_has_all_groups_and_exact_mixture_pairs():
    cases = ex506.case_manifest()
    assert len(cases) == 21
    assert len({case["id"] for case in cases}) == 21
    mixture = [case for case in cases if case["group"] == "measured_mixture_comparison"]
    assert {(case["sample"], case["window"]) for case in mixture} == {
        (sample, window) for sample in ("FeNiCo", "NiCo", "FeCo", "NiFe")
        for window in ("Co2p", "Fe2p")}


@pytest.mark.parametrize("blocks", [[], [{"sample": "CoO"}, {"sample": "CoO"}]])
def test_missing_or_duplicate_ex506_sample_is_not_silently_ignored(blocks):
    with pytest.raises(ValueError):
        ex506.select_block(blocks, "CoO")


def test_missing_models_and_data_still_write_every_case(monkeypatch, tmp_path):
    monkeypatch.setattr(ex506, "ROOT", tmp_path)
    monkeypatch.setattr(ex506, "VMS", tmp_path / "absent.vms")
    output = tmp_path / "results.json"
    assert ex506.main(["--output", str(output)]) == 1
    report = json.loads(output.read_text(encoding="utf-8"))
    assert len(report["cases"]) == 21
    assert all(row["status"] == "fail" for row in report["cases"])
    assert len(report["assets"]) > 0
    assert report["errors"]
    assert "raw_reference" in report["interpretation"]
    assert "component areas" in report["interpretation"]
    assert "not been independently established" in report["interpretation"]
    assert "peak-normalized references" not in report["interpretation"]


def test_empty_copper_selection_fails_walkthrough(monkeypatch):
    monkeypatch.setattr(walkthrough, "sniff_and_import", lambda path: [])
    with pytest.raises(ValueError, match="Expected 4 regions"):
        walkthrough.t_predict_cu2p_thermo()


def test_duplicate_copper_cannot_replace_a_missing_position():
    regions = [SimpleNamespace(name=name) for name in ("P4·Cu2p", "P5·Cu2p", "P6·Cu2p", "P6·Cu2p")]
    with pytest.raises(ValueError, match="identity"):
        walkthrough.exact_regions(regions, walkthrough.CU_NAMES)


def test_all_ten_reference_checks_run_even_if_models_are_missing(monkeypatch):
    def missing(window):
        raise FileNotFoundError(window)

    monkeypatch.setattr(walkthrough, "predictor_for", missing)
    result = walkthrough.t_reference_library_selfchecks()
    assert len(result["spectra"]) == 10
    assert len(result["errors"]) == 10
    assert len([r for r in result["spectra"] if "/Cu2p/" in r["id"]]) == 3


def test_binding_energy_conversion_uses_metadata_not_axis_magnitude():
    axis = np.array([700.0, 701.0])
    np.testing.assert_array_equal(ex506.binding_energy(axis, SimpleNamespace(abscissaLabel="binding energy")), axis)
    np.testing.assert_allclose(ex506.binding_energy(axis, SimpleNamespace(abscissaLabel="kinetic energy", sourceEnergy=1486.61)), [786.61, 785.61])
    with pytest.raises(ValueError):
        ex506.binding_energy(axis, SimpleNamespace(abscissaLabel="unknown"))


def test_thermo_rule_regression_retains_missing_evidence_and_measured_auger(monkeypatch):
    fixture = Path(__file__).parent / "data/thermo_identify"
    monkeypatch.setattr(walkthrough, "THERMO", fixture)
    result = walkthrough.t_textbook_identify_thermo()
    assert len(result["assignments"]) == 24
    assert result["rule_contract"] == "missing_evidence_retained_20260926"
    assert "not a scientific accuracy improvement" in result["interpretation"]
    evidence = result["p5_evidence"]
    assert evidence["CuInS2"]["z_total"] == pytest.approx(.5891543775703413, abs=1e-10)
    assert evidence["Cu2O"]["z_total"] == pytest.approx(.9404151703756385, abs=1e-10)
    assert evidence["Cu(0)"]["z_alpha"] > 5
    assert evidence["Cu2O"]["alpha_measured"] == pytest.approx(1849.3000537109376, abs=1e-9)
    assert evidence["CuInS2"]["veto_reasons"] == []
    assert evidence["CuInS2"]["evidence_gaps"] == ["元素 In/S 无可用窄扫峰"]
    assert "证据不足" in evidence["CuInS2"]["verdict"]
    assert set(evidence["same_sample_regions"]) == {
        "P5·C1s", "P5·Cu2p", "P5·CuLM2", "P5·O1s", "P5·XPS Survey", "P5·Zr3d"}
    assert next(row for row in result["assignments"] if row["region"] == "P5·Cu2p")["best_state"] == "CuInS2"


@pytest.mark.parametrize("violation", ["missing_veto", "missing_gap", "missing_confidence", "wrong_order", "wrong_best", "metal_auger"])
def test_p5_rule_contract_rejects_false_absence_confidence_or_discrimination(violation):
    from autoxps.identify.engine import Assignment

    missing = Assignment("CuInS2", 932.6, .5, z_alpha=.6665,
                         evidence_gaps=["元素 In/S 无可用窄扫峰"])
    oxide = Assignment("Cu2O", 932.43, 1.5417, z_alpha=.4064, z_auger=.3335,
                       alpha_measured=1849.3)
    metal = Assignment("Cu(0)", 932.62, .9, z_alpha=6.4665, z_auger=6.9998)
    candidates = [missing, oxide, metal]
    if violation == "missing_veto":
        missing.veto_reasons = ["In/S absent"]
    elif violation == "missing_gap":
        missing.evidence_gaps = []
    elif violation == "missing_confidence":
        candidates[0] = SimpleNamespace(**missing.__dict__, veto=False, verdict="高可信", z_total=missing.z_total)
    elif violation == "wrong_order":
        candidates.reverse()
    elif violation == "metal_auger":
        metal.z_alpha = .2
    best = oxide if violation == "wrong_best" else next(a for a in candidates if a.state == "CuInS2")
    with pytest.raises(ValueError):
        walkthrough._p5_candidate_evidence(SimpleNamespace(assignments=candidates, best=best))
