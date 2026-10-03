"""Deterministic EX506 evaluation; human fit comparisons are not certified truth.

Run: python scripts/validate_ex506.py --output build/scientific-acceptance/ex506.json
All expected cases are retained, including missing inputs and failed refinements.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import autoxps._prelude  # noqa: F401, E402
import numpy as np  # noqa: E402

from autoxps.core.importers import sniff_and_import  # noqa: E402
from autoxps.core.model import XPSRegion  # noqa: E402
from autoxps.ml.predict import PhasePredictor  # noqa: E402
from autoxps_vamas.vamas_parser import VamasParser  # noqa: E402
import scientific_checks as checks  # noqa: E402

VMS = ROOT.parent / "xpsdeeplearning/src/xpsdeeplearning/data/measured/EX502-506 Fe, Ni, Co mixed oxides.vms"
COMP_RE = re.compile(r"CASA comp \(\*(.+?)\*\).*?Area ([0-9.eE+-]+)")
WINDOWS = {"Co2p": (765.0, 815.0), "Fe2p": (698.0, 748.0)}
REFERENCES = {
    "Co2p": {"Co metal": "Co2p_Co_metal.txt", "Co3O4": "Co2p_Co3O4.txt", "CoO": "Co2p_CoO.txt"},
    "Fe2p": {"Fe metal": "Fe2p_Fe_metal.txt", "Fe2O3": "Fe2p_Fe2O3.txt",
             "Fe3O4": "Fe2p_Fe3O4.txt", "FeO": "Fe2p_FeO.txt"},
}
PURE = {"Co3O4": ("Co2p", "Co3O4"), "CoO": ("Co2p", "CoO"),
        "Fe": ("Fe2p", "Fe metal"), "FeO": ("Fe2p", "FeO"),
        "Fe3O4": ("Fe2p", "Fe3O4"), "Fe2O3": ("Fe2p", "Fe2O3")}
MIXTURES = ("FeNiCo", "NiCo", "FeCo", "NiFe")
COMBINED_SAMPLES = set(MIXTURES) | set(PURE) | {"Co", "Ni", "NiO"}


def reference_dir(window: str) -> Path:
    return ROOT / "data" / ("references" if window == "Co2p" else "references-fe2p")


def case_manifest() -> list[dict]:
    cases = []
    for window, refs in REFERENCES.items():
        for phase, filename in refs.items():
            cases.append({"id": f"reference/{window}/{phase}", "group": "reference_selfcheck",
                          "window": window, "sample": phase, "reference_file": filename,
                          "comparison": {phase: 1.0}})
    for sample, (window, phase) in PURE.items():
        cases.append({"id": f"standard/{sample}/{window}", "group": "same_source_pure_standard",
                      "sample": sample, "window": window, "comparison": {phase: 1.0}})
    for sample in MIXTURES:
        for window in WINDOWS:
            cases.append({"id": f"mixture/{sample}/{window}", "group": "measured_mixture_comparison",
                          "sample": sample, "window": window})
    return cases


def input_paths() -> list[Path]:
    paths = [VMS, Path(__file__), Path(checks.__file__)]
    paths.extend((ROOT / "src").rglob("*.py"))
    paths.extend((ROOT / "autoxps_vamas").rglob("*.py"))
    for window, refs in REFERENCES.items():
        paths.extend(ROOT / "data/models" / window.lower() / filename for filename in ("best.json", "best.pt"))
        paths.extend(reference_dir(window) / filename for filename in refs.values())
    return paths


def binding_energy(axis, block) -> np.ndarray:
    label = str(getattr(block, "abscissaLabel", "")).strip().lower()
    values = np.asarray(axis, dtype=float)
    if label == "binding energy":
        return values
    checks.require(label == "kinetic energy", f"Unknown energy axis: {label}")
    hv = float(getattr(block, "sourceEnergy", 0.0))
    checks.require(np.isfinite(hv) and hv > 0, "Missing or invalid source energy")
    return hv - values


def load_blocks() -> list[dict]:
    parser = VamasParser()
    spectra = parser.parse_file(str(VMS))
    checks.require(len(spectra) == len(parser.blocks) == 68, "Expected exactly 68 EX506 blocks")
    blocks = []
    for index, (spec, block) in enumerate(zip(spectra, parser.blocks)):
        if str(spec.get("spectrum_type", "")) != "Ni 2p-Co 2p-Fe 2p":
            continue
        checks.require(len(spec["data"]["x"]) == 2053, "Expected 2053 combined-spectrum points")
        blocks.append({"sample": str(spec.get("group_name", "")), "block_index": index,
                       "comps": COMP_RE.findall(block.commentLines),
                       "be": binding_energy(spec["data"]["x"], block),
                       "counts": np.asarray(spec["data"]["y0"], dtype=float),
                       "axis_label": str(block.abscissaLabel), "hv_eV": float(block.sourceEnergy)})
    checks.require(len(blocks) == 13, "Expected exactly 13 combined spectra")
    checks.require({block["sample"] for block in blocks} == COMBINED_SAMPLES, "Combined sample set mismatch")
    return blocks


def select_block(blocks: list[dict], sample: str) -> dict:
    selected = [block for block in blocks if block["sample"] == sample]
    checks.require(len(selected) == 1, f"Expected one block for {sample}, got {len(selected)}")
    return selected[0]


def slice_region(block: dict, lo: float, hi: float) -> XPSRegion:
    mask = (block["be"] >= lo) & (block["be"] <= hi)
    checks.require(int(mask.sum()) >= 50, "Insufficient measured window points")
    return XPSRegion(name=block["sample"], be=block["be"][mask], counts=block["counts"][mask],
                     meta={"origin": "EX506", "source_path": str(VMS)})


def truth_per_element(comps, element: str) -> dict:
    phases = REFERENCES[f"{element}2p"]
    areas = {phase: 0.0 for phase in phases}
    for name, area in comps:
        phase = {"Co": "Co metal", "Fe": "Fe metal"}.get(name, name)
        if phase in areas:
            value = float(area)
            checks.require(np.isfinite(value) and value >= 0, "Invalid CasaXPS comparison area")
            areas[phase] += value
    total = sum(areas.values())
    checks.require(total > 0, f"No positive CasaXPS comparison area for {element}")
    return {phase: value / total for phase, value in areas.items()}


def load_predictors() -> tuple[dict, list[str]]:
    predictors, errors = {}, []
    for window in WINDOWS:
        try:
            predictors[window] = PhasePredictor.load(ROOT / "data/models" / window.lower(), reference_dir(window))
        except Exception as exc:
            predictors[window] = f"{type(exc).__name__}: {exc}"
            errors.append(f"{window} model unavailable: {exc}")
    return predictors, errors


def evaluate_case(case: dict, blocks, predictors: dict) -> dict:
    predictor = predictors[case["window"]]
    checks.require(not isinstance(predictor, str), f"Model unavailable: {predictor}")
    if case["group"] == "reference_selfcheck":
        regions = sniff_and_import(reference_dir(case["window"]) / case["reference_file"])
        checks.require(len(regions) == 1, "Expected one reference spectrum")
        return checks.evaluate_model(regions[0], predictor, case["comparison"])
    checks.require(isinstance(blocks, list), f"EX506 input unavailable: {blocks}")
    block = select_block(blocks, case["sample"])
    comparison = case.get("comparison")
    if comparison is None:
        comparison = truth_per_element(block["comps"], case["window"][:2])
    region = slice_region(block, *WINDOWS[case["window"]])
    result = checks.evaluate_model(region, predictor, comparison)
    result.update(block_index=block["block_index"], axis_label=block["axis_label"], hv_eV=block["hv_eV"])
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/scientific-acceptance/ex506.json")
    args = parser.parse_args(argv)
    checks.seed_cpu()
    report = checks.new_report("EX506", input_paths())
    report["interpretation"] = (
        "Reference selfchecks, same-source pure standards and measured-mixture comparisons are separate. "
        "Mixtures use embedded CasaXPS human fits, not certified truth. Independent blind validation is not established. "
        "Refinement fractions use raw_reference intensity-mixing coefficients; CasaXPS comparisons use component areas. "
        "Their quantitative equivalence has not been independently established."
    )
    predictors, errors = load_predictors()
    report["errors"].extend(errors)
    try:
        blocks = load_blocks()
    except Exception as exc:
        blocks = f"{type(exc).__name__}: {exc}"
        report["errors"].append(blocks)
    for case in case_manifest():
        report["cases"].append(checks.run_case(case, lambda case=case: evaluate_case(case, blocks, predictors)))
    return checks.finish_report(report, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
