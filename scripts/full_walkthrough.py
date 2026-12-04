"""Deterministic functional acceptance on explicit fixtures and measured cases.

Run: python scripts/full_walkthrough.py --output build/scientific-acceptance/walkthrough.json
PASS means these contracts passed; it does not certify chemical quantification.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import autoxps._prelude  # noqa: F401, E402
import numpy as np  # noqa: E402

from autoxps.core.importers import sniff_and_import  # noqa: E402
from autoxps.core.model import XPSRegion  # noqa: E402
from autoxps.ml.predict import PhasePredictor  # noqa: E402
import scientific_checks as checks  # noqa: E402
import validate_ex506 as ex506  # noqa: E402

COOX = ROOT.parent / "KherveFitting_1.921/Backup/CoOx_26g03_085309.json"
THERMO = ROOT.parent / "Experiment"
MEASURED = ROOT.parent / "xpsdeeplearning/src/xpsdeeplearning/data/measured"
FE_VMS = MEASURED / "Fe_all_measured.vms"
CU_NAMES = {f"P{i}·Cu2p" for i in (4, 5, 6, 8)}
FE_SAMPLES = {"301 Fe metal original": "Fe metal", "302 FeO original": "FeO",
              "303 Fe3O4 original": "Fe3O4", "304 Fe2O3 original": "Fe2O3"}
REF_DIRS = {"Co2p": "references", "Cu2p": "references-cu2p", "Fe2p": "references-fe2p"}
REFS = dict(ex506.REFERENCES, Cu2p={"Cu metal": "Cu2p_Cu_metal.txt", "Cu2O": "Cu2p_Cu2O.txt", "CuO": "Cu2p_CuO.txt"})


def predictor_for(window: str):
    return PhasePredictor.load(ROOT / "data/models" / window.lower(), ROOT / "data" / REF_DIRS[window])


def unique_region(regions, name):
    matches = [region for region in regions if region.name == name]
    checks.require(len(matches) == 1, f"Expected one {name}, got {len(matches)}")
    return matches[0]


def exact_regions(regions, expected_names: set) -> None:
    checks.require(len(regions) == len(expected_names), f"Expected {len(expected_names)} regions, got {len(regions)}")
    checks.require({region.name for region in regions} == expected_names, "Region identity set mismatch")


def spectrum_contract(region, n: int, limits) -> dict:
    result = checks.region_metrics(region)
    checks.require(region.n_points == n, f"Expected {n} points, got {region.n_points}")
    checks.require(np.allclose(region.be[[0, -1]], limits, atol=1e-3, rtol=0), "Energy range mismatch")
    return result


def combined_cases(rows: list[dict]) -> dict:
    checks.require(bool(rows), "No spectra were evaluated")
    return {"spectra": rows, "errors": [f"Failed spectrum: {row['id']}" for row in rows if row["status"] != "pass"]}


def t_text_import():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "c1s.csv"
        be = np.linspace(280, 292, 241)
        counts = 500 * np.exp(-((be - 284.8) ** 2) / 0.5) + 10
        path.write_text("\n".join(f"{b:.2f},{c:.1f}" for b, c in zip(be, counts)), encoding="utf-8")
        regions = sniff_and_import(path)
        checks.require(len(regions) == 1, "Expected one text region")
        region = regions[0]
        result = spectrum_contract(region, 241, (280, 292))
        peak = float(region.be[np.argmax(region.counts)])
        checks.require(abs(peak - 284.8) <= 0.025, "Synthetic C1s peak moved")
        assets, errors = checks.asset_manifest([path])
        return {"input": result, "peak_be_eV": peak, "generated_assets": assets, "errors": errors}


def t_kfitting_import():
    regions = sniff_and_import(COOX)
    exact_regions(regions, {"Co2p", "Co2p1"})
    return {"regions": [spectrum_contract(r, 829, (771.08, 812.48)) for r in regions]}


def t_vgd_single_and_dir():
    single = sniff_and_import(ROOT / "tests/data/thermo/4/Group/Cu2p Scan.VGD")
    exact_regions(single, {"Cu2p"})
    spectrum_contract(single[0], 451, (925, 970))
    checks.require(abs(float(single[0].meta["hv"]) - 1486.6800537109375) < 1e-6, "Thermo source energy mismatch")
    regions = sniff_and_import(THERMO)
    checks.require(len(regions) == 38, f"Expected 38 Thermo regions, got {len(regions)}")
    copper = [region for region in regions if region.name.endswith("·Cu2p")]
    exact_regions(copper, CU_NAMES)
    return {"region_count": len(regions), "copper": [spectrum_contract(r, 451, (925, 970)) for r in copper]}


def t_vamas_kratos():
    regions = sniff_and_import(ROOT / "tests/data/bam_jrc620001.vms")
    checks.require(len(regions) == 13, "Expected 13 BAM regions")
    ti = unique_region(regions, "Ti2p")
    return {"region_count": len(regions), "Ti2p": spectrum_contract(ti, 251, (447.5, 472.5))}


def t_vamas_specs():
    regions = sniff_and_import(ex506.VMS)
    checks.require(len(regions) == 68, "Expected 68 EX506 regions")
    for region in regions:
        checks.region_metrics(region)
    return {"region_count": len(regions)}


def t_avantage_xlsx():
    path = ROOT / "tests/data/Ag_Metal_Avantage.xlsx"
    regions = sniff_and_import(path)
    expected = {"Survey": (2721, (-9.92, 1350.08)), "O1s": (201, (525.08, 545.08)),
                "C1s": (191, (279.08, 298.08)), "Ag3d": (201, (360.08, 380.08))}
    exact_regions(regions, set(expected))
    return {"regions": [spectrum_contract(r, *expected[r.name]) for r in regions]}


def t_predict_co2p():
    region = unique_region(sniff_and_import(COOX), "Co2p")
    predictor = predictor_for("Co2p")
    cnn = checks.cnn_metrics(predictor.predict(region), predictor.phases)
    checks.require(max(cnn["fractions"], key=cnn["fractions"].get) == "Co3O4", "CoOx expected CNN dominant phase Co3O4")
    return {"input": checks.region_metrics(region), "cnn": cnn,
            "interpretation": "Regression against the previous human Co3O4 interpretation"}


def t_refine_co2p():
    region = unique_region(sniff_and_import(COOX), "Co2p")
    return checks.evaluate_model(region, predictor_for("Co2p"), {"Co3O4": 1.0})


def t_predict_cu2p_thermo():
    regions = [r for r in sniff_and_import(THERMO) if r.name.endswith("·Cu2p")]
    exact_regions(regions, CU_NAMES)
    predictor = predictor_for("Cu2p")
    return combined_cases([checks.run_case({"id": r.name, "group": "external_measured_case"},
                                          lambda r=r: checks.evaluate_model(r, predictor)) for r in regions])


def fe_standard_regions():
    from autoxps_vamas.vamas_parser import VamasParser

    parser = VamasParser()
    spectra = parser.parse_file(str(FE_VMS))
    checks.require(len(spectra) == len(parser.blocks), "Fe block/parser count mismatch")
    regions = {}
    for spec, block in zip(spectra, parser.blocks):
        key = str(spec.get("group_name", ""))
        if key not in FE_SAMPLES or str(spec.get("spectrum_type")) != "Fe2p":
            continue
        checks.require(key not in regions, f"Duplicate Fe standard: {key}")
        be = ex506.binding_energy(spec["data"]["x"], block)
        regions[key] = XPSRegion("Fe2p", be, spec["data"]["y0"], meta={"source_path": str(FE_VMS)})
    checks.require(set(regions) == set(FE_SAMPLES), "Missing one or more of four Fe standards")
    return regions


def t_predict_fe2p_standards():
    regions = fe_standard_regions()
    predictor = predictor_for("Fe2p")
    return combined_cases([checks.run_case({"id": sample, "group": "same_source_pure_standard"},
                                          lambda sample=sample: checks.evaluate_model(
                                              regions[sample], predictor, {FE_SAMPLES[sample]: 1.0}))
                           for sample in FE_SAMPLES])


def t_textbook_identify_thermo():
    from autoxps.identify.engine import identify_all
    from autoxps.knowledge.textbook import TextbookKB

    regions, kb = sniff_and_import(THERMO), TextbookKB.load()
    reports = identify_all(regions, kb)
    checks.require(len(reports) == 24, f"Expected 24 identifiable regions, got {len(reports)}")
    lookup = {r.region: r for r in reports}
    checks.require(len(lookup) == 24, "Duplicate identified region names")
    p5_evidence = _p5_rule_evidence(lookup["P5·Cu2p"], regions, kb)
    for name in ("P4·Zr3d", "P5·Zr3d", "P7·Zr3d", "P8·Zr3d"):
        best = lookup[name].best
        checks.require(best is not None and best.state == "ZrO_2", f"{name} expected ZrO_2")
    return {"interpretation": "Rule-engine regression, not independent chemical truth. "
            "Missing In/S evidence retains CuInS2 with an insufficient-evidence verdict; "
            "this replaces the historical forced Cu2O top label, not a scientific accuracy improvement.",
            "rule_contract": "missing_evidence_retained_20260926", "p5_evidence": p5_evidence,
            "assignments": [{"region": r.region, "source": r.source, "energy_shift_eV": r.shift_applied,
                             "best_state": r.best.state if r.best else None} for r in reports]}


def _p5_rule_evidence(report, regions, kb):
    from autoxps.core.context import effective_shift, sample_key
    from autoxps.identify.engine import identify_region

    region = unique_region(regions, "P5·Cu2p")
    peers = [r for r in regions if sample_key(r) == sample_key(region)]
    unique_region(peers, "P5·CuLM2")
    unique_region(peers, "P5·C1s")
    isolated = identify_region(region, kb, peers, shift=effective_shift(region, peers))
    checks.require(report.shift_applied == isolated.shift_applied,
                   "P5 calibration changed when other samples were removed")
    checks.require([a.state for a in isolated.assignments] == [a.state for a in report.assignments],
                   "P5 candidates changed when other samples were removed")
    checks.require(np.allclose([a.z_total for a in isolated.assignments],
                               [a.z_total for a in report.assignments], rtol=0, atol=1e-12),
                   "P5 scores changed when other samples were removed")
    result = _p5_candidate_evidence(report)
    result["same_sample_regions"] = [r.name for r in peers]
    return result


def _p5_candidate_evidence(report):
    candidates = {a.state: a for a in report.assignments}
    cu2o, metal, missing = (candidates[name] for name in ("Cu2O", "Cu(0)", "CuInS2"))
    checks.require(cu2o.z_alpha < 1.0 and metal.z_alpha > 5.0, "P5 Auger parameter no longer separates Cu2O/metal")
    checks.require(cu2o.z_auger < 1.0 and metal.z_auger > 5.0, "P5 measured Auger energy discrimination failed")
    checks.require(abs(cu2o.alpha_measured - 1849.3) <= .4, "P5 measured Auger parameter changed")
    checks.require(not missing.veto and "元素 In/S 无可用窄扫峰" in missing.evidence_gaps,
                   "P5 unmeasured In/S must retain CuInS2 without a veto")
    checks.require("证据不足" in missing.verdict, "P5 missing evidence was presented as confidence")
    checks.require(report.best is missing, "P5 best must retain the lowest-z non-vetoed CuInS2 candidate")
    scores = checks.finite_vector([a.z_total for a in report.assignments], "P5 rule scores")
    checks.require(np.all(np.diff(scores) >= 0) and missing.z_total < cu2o.z_total < metal.z_total,
                   "P5 candidates must retain their measured z ordering")
    return {a.state: {"z_total": a.z_total, "z_alpha": a.z_alpha, "z_auger": a.z_auger,
                      "alpha_measured": a.alpha_measured, "evidence_gaps": a.evidence_gaps,
                      "veto_reasons": a.veto_reasons, "verdict": a.verdict}
            for a in (missing, cu2o, metal)}


def t_export_report():
    from autoxps.core.results import analysis_notes
    from autoxps.fit.refine import refine
    from autoxps.report.xlsx import export_report
    import openpyxl

    region = unique_region(sniff_and_import(COOX), "Co2p")
    predictor = predictor_for("Co2p")
    cnn = predictor.predict(region)
    refined = refine(region, predictor.library, init_fractions=cnn["fractions"])
    metrics = checks.fit_metrics(refined, predictor.phases, {"Co3O4": 1.0})
    with tempfile.TemporaryDirectory() as directory:
        path = export_report(Path(directory) / "report.xlsx", region, cnn, refined, energy_shift=0.2)
        workbook = openpyxl.load_workbook(path, data_only=True)
        try:
            checks.require(set(workbook.sheetnames) == {"Co2p", "诊断", "Summary"}, "Report sheets mismatch")
            rows = tuple(workbook["诊断"].values)
            # 前七列按位置读，最后一列是数据工作表名；两者之间的列（来源指纹等）由各自的测试核对。
            checks.require(rows[0][:7] == ("区域", "实际拟合点数", "峰高归一残差 RMSE", "残差 lag-1 相关",
                                          "Durbin–Watson", "完整分析说明", "数据源")
                           and rows[0][-1] == "数据工作表",
                           "Diagnostic sheet layout changed; update this check with it")
            diagnostic = rows[1]
            expected = refined.diagnostics
            values = np.asarray(diagnostic[1:5], dtype=float)
            recorded = np.asarray([expected.n_points, expected.residual_rmse,
                                   expected.residual_lag1, expected.durbin_watson], dtype=float)
            checks.require(np.allclose(values, recorded, rtol=1e-12, atol=1e-14, equal_nan=True),
                           "Exported diagnostics differ from this fit")
            checks.require(diagnostic[5] == analysis_notes(dict(cnn, refined=refined)),
                           "Exported diagnostic explanation differs from this fit")
            checks.require(diagnostic[-1] == "Co2p", "Diagnostic data sheet identity mismatch")
            sheet = workbook["Co2p"]
            checks.require(sheet.max_row == 830 and sheet.max_column == 3, "Exported data dimensions mismatch")
            values = np.asarray(list(sheet.iter_rows(min_row=2, values_only=True)), dtype=float)
            checks.require(np.isfinite(values).all(), "Nonfinite exported data")
            checks.require(np.allclose(values[:, 0], region.be + 0.2), "Export energy calibration mismatch")
            checks.require(np.allclose(values[:, 1], region.counts), "Export altered measured counts")
            model = np.interp(region.be, refined.grid, refined.model_curve * refined.normalization_peak)
            checks.require(np.allclose(values[:, 2], model), "Export model lost alignment or normalization")
        finally:
            workbook.close()
        metrics["exported_rows"] = len(values)
    return metrics


def t_sim_dataset():
    import h5py
    from autoxps.knowledge.library import ReferenceLibrary
    from autoxps.sim.dataset import generate

    library = ReferenceLibrary.load(ROOT / "data/references-cu2p")
    with tempfile.TemporaryDirectory() as directory:
        path = generate(library, n=50, seed=checks.SEED, out_path=Path(directory) / "mini.h5")
        with h5py.File(path, "r") as stream:
            y, labels = stream["y"][:], stream["labels"][:]
            checks.require(y.shape == (50, len(library.grid)) and labels.shape == (50, 3), "Synthetic dimensions mismatch")
            checks.require(np.isfinite(y).all() and np.all(y >= 0), "Invalid synthetic spectra")
            for fractions in labels:
                checks.fraction_map(library.phase_names, fractions)
            checks.require(np.allclose(stream["x"][:], library.grid), "Synthetic energy grid mismatch")
            checks.require(json.loads(stream.attrs["meta"])["phases"] == library.phase_names, "Synthetic labels mismatch")
        assets, errors = checks.asset_manifest([path])
        return {"spectra": 50, "points": len(library.grid), "generated_assets": assets, "errors": errors}


def t_cold_start_entry():
    with tempfile.TemporaryDirectory() as directory:
        data = Path(directory) / "s.csv"
        data.write_text("780.0,100\n780.1,200\n780.2,150\n", encoding="utf-8")
        env = dict(os.environ, AUTOXPS_EXIT_AFTER_SHOW="1", QT_QPA_PLATFORM="offscreen",
                   PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        proc = subprocess.run([sys.executable, "-m", "autoxps", str(data)], capture_output=True,
                              text=True, encoding="utf-8", errors="replace", cwd=ROOT, env=env, timeout=180)
        return {"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr,
                "errors": [] if proc.returncode == 0 else [f"Cold start exited {proc.returncode}"]}


def reference_case(window, phase, filename, predictor):
    regions = sniff_and_import(ROOT / "data" / REF_DIRS[window] / filename)
    checks.require(len(regions) == 1, "Expected one reference spectrum")
    result = checks.evaluate_model(regions[0], predictor, {phase: 1.0})
    refined = result.get("refined")
    if refined is not None:
        if refined["r_squared"] < 0.98:
            result["errors"].append("Reference selfcheck R squared < 0.98")
        if refined["fractions"][phase] < 0.90:
            result["errors"].append(f"Reference selfcheck expected {phase} fraction >= 0.90")
    return result


def t_reference_library_selfchecks():
    rows = []
    for window, references in REFS.items():
        for phase, filename in references.items():
            case = {"id": f"reference/{window}/{phase}", "group": "reference_selfcheck"}
            rows.append(checks.run_case(case, lambda window=window, phase=phase, filename=filename:
                                       reference_case(window, phase, filename, predictor_for(window))))
    checks.require(len(rows) == 10, "Expected 10 reference selfchecks")
    return combined_cases(rows)


def t_invalid_inputs():
    from autoxps.fit.refine import refine

    predictor = predictor_for("Co2p")
    grid = predictor.be_grid
    invalid = {"zero": XPSRegion("zero", grid, np.zeros_like(grid)),
               "flat": XPSRegion("flat", grid, np.ones_like(grid)),
               "unrelated": XPSRegion("wrong region", grid + 1000, np.linspace(1, 10, len(grid))),
               "short": XPSRegion("short", grid[:3], np.array([1., 2., 1.]))}
    rejected = []
    for name, region in invalid.items():
        operations = {"refine": lambda region=region: refine(region, predictor.library)}
        if name != "short":
            operations["predict"] = lambda region=region: predictor.predict(region)
        for operation, function in operations.items():
            try:
                function()
            except ValueError as exc:
                rejected.append({"case": name, "operation": operation, "reason": str(exc)})
            else:
                raise ValueError(f"{operation} accepted invalid input {name}")
    checks.require(len(rejected) == 7, "Expected seven invalid-input rejections")
    return {"rejections": rejected}


def input_paths():
    paths = [COOX, THERMO, FE_VMS, ex506.VMS, Path(__file__), Path(checks.__file__), Path(ex506.__file__),
             ROOT / "tests/data/thermo/4/Group/Cu2p Scan.VGD", ROOT / "tests/data/bam_jrc620001.vms",
             ROOT / "tests/data/Ag_Metal_Avantage.xlsx", ROOT / "data/knowledge/元素XPS知识库.md"]
    paths.extend((ROOT / "src").rglob("*.py"))
    paths.extend((ROOT / "autoxps_vamas").rglob("*.py"))
    for window, references in REFS.items():
        paths.extend(ROOT / "data" / REF_DIRS[window] / filename for filename in references.values())
        paths.extend(ROOT / "data/models" / window.lower() / filename for filename in ("best.json", "best.pt"))
    return paths


CHECKS = (t_text_import, t_kfitting_import, t_vgd_single_and_dir, t_vamas_kratos, t_vamas_specs,
          t_avantage_xlsx, t_predict_co2p, t_refine_co2p, t_predict_cu2p_thermo,
          t_predict_fe2p_standards, t_textbook_identify_thermo, t_export_report, t_sim_dataset,
          t_cold_start_entry, t_reference_library_selfchecks, t_invalid_inputs)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/scientific-acceptance/walkthrough.json")
    args = parser.parse_args(argv)
    checks.seed_cpu()
    report = checks.new_report("functional_walkthrough", input_paths())
    report["thresholds"]["reference_selfcheck"] = {"min_r_squared": 0.98, "min_expected_fraction": 0.90}
    report["interpretation"] = "Functional and same-source regression acceptance; not independent certification of sample composition"
    for operation in CHECKS:
        case = {"id": operation.__name__, "group": "functional_acceptance"}
        report["cases"].append(checks.run_case(case, operation))
    return checks.finish_report(report, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
