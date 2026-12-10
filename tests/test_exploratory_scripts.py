"""探索入口回归：真实导入、校准方向、失败证据及后续案例保留。"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import savemat

from autoxps.core.importers.phi import read_spe
from autoxps.core.model import XPSRegion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_phi_human as phi  # noqa: E402
import validate_co2p as co  # noqa: E402
import validate_thermo as thermo  # noqa: E402
from contracts import call

DATA = ROOT / "tests" / "data"


def prediction():
    return {"phases": ["CoO", "Co3O4", "Co metal"], "fractions": np.array([.2, .7, .1]),
            "std": np.array([.01, .02, .01])}


def fitted():
    return SimpleNamespace(phases=prediction()["phases"], fractions=np.array([.2, .7, .1]),
                           shift_eV=.1, fwhm_eV=.3, r_squared=.97)


def stub_predictor(monkeypatch, module, callback=None):
    calls = []
    predictor = SimpleNamespace(library=object(), phases=call(prediction)["phases"])

    def predict(region):
        calls.append(region)
        return callback(region) if callback else prediction()

    predictor.predict = predict
    monkeypatch.setattr(module.PhasePredictor, "load", lambda *args: predictor)
    if hasattr(module, "refine"):
        monkeypatch.setattr(module, "refine", lambda *args, **kwargs: fitted())
    return calls


def vamas_file(path, axis="Kinetic Energy", species="Cu", points=901):
    """实际可解析的最小 NORM VAMAS，不替换导入器。"""
    values = list(range(1, points+1))
    rows = ["VAMAS Surface Chemical Analysis Standard Data Transfer Format 1988 May 4",
            "AutoXPS test", "Synthetic", "Synthetic", "Synthetic", 0,
            "NORM", "REGULAR", 1, 0, 0, 0, 0, 0, 1,
            species+"2p", "Synthetic", 2026, 1, 1, 0, 0, 0, 0, 0, "XPS",
            "Mg K alpha", 1253.6, 0, 0, 0, 0, 180, "FAT", 20, 1, 0, 0,
            0, 0, 0, 0, species, "2p", -1, axis, "eV", 280., .05,
            1, "Counts", "counts/s", "count rate", 1, 3, 0, 0, 0, 0, 0,
            len(values), min(values), max(values), *values]
    path.write_text("\n".join(map(str, rows)) + "\n", encoding="utf-8")
    return path


def co_file(path, name="Co2p", peaks=None):
    path.write_text(json.dumps({"Core levels": {
        name: {"B.E.": [778., 779., 780.], "Raw Data": [10., 50., 20.],
               "Fitting": {"Peaks": {"Co3O4": {}} if peaks is None else peaks}}}}),
        encoding="utf-8")
    return path


def phi_files(folder, name="Cu2p", stem="sample"):
    folder.mkdir(parents=True, exist_ok=True)
    header = (f"SOFH\r\nNoSpectralReg: 1\r\n"
              f"SpectralRegDef: 1 1 {name} 11 451 -0.1 970.0 925.0\r\n"
              "XraySource: Al 1486.6 mono\r\nEOFH\r\n")
    spe = folder / (stem+".spe")
    spe.write_bytes(header.encode("ascii") + np.linspace(1, 500, 451).astype("<f4").tobytes())
    bands = np.zeros((16, 2))
    bands[9], bands[15] = [932.5, 952.5], [80., 20.]
    savemat(folder / (stem+".fit"), {"RegionName": name, "BandInfo": bands,
                                    "ChemStateNames": np.array(["CuO", "CuO"], dtype=object)})
    return spe


def stub_identify(monkeypatch, shift=0.):
    monkeypatch.setattr(phi.TextbookKB, "load",
                        lambda: SimpleNamespace(find_by_region=lambda name: None))
    monkeypatch.setattr(phi, "identify_all",
                        lambda regions, kb: [SimpleNamespace(region=r.name, shift_applied=shift,
                                                             assignments=[]) for r in regions])
    monkeypatch.setattr(phi, "find_peaks", lambda reg, shift: [(932.5, 1.), (952.5, 1.)])


@pytest.mark.parametrize("module", [co, thermo, phi])
def test_defaults_write_build_exploratory_not_history(module):
    output = module.options([]).output
    assert output.parent == ROOT / "build" / "exploratory"
    assert output.suffix == ".md"


@pytest.mark.parametrize("script", ["validate_co2p", "validate_thermo", "compare_phi_human"])
def test_real_cli_missing_input_writes_failure_report(script, tmp_path):
    output = tmp_path / "nested" / (script+".md")
    command = [sys.executable, str(ROOT / "scripts" / (script+".py")),
               "--input", str(tmp_path / "missing"), "--output", str(output),
               "--model", str(tmp_path / "missing-model"), "--refs", str(tmp_path / "missing-refs")]
    if script == "validate_thermo":
        command += ["--cu111", str(tmp_path / "missing.vms")]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    completed = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, timeout=90)
    assert completed.returncode == 1, completed.stderr.decode("utf-8")
    text = output.read_text(encoding="utf-8")
    assert "错误" in text and str(tmp_path / "missing") in text
    assert "退出 0 仅表示处理完成" in text
    assert "Traceback" not in completed.stderr.decode("utf-8")


@pytest.mark.parametrize("axis", ["Kinetic Energy", "Binding Energy"])
def test_thermo_actual_vamas_reaches_predictor_with_one_axis_conversion(axis, tmp_path, monkeypatch):
    source = vamas_file(tmp_path / "copper.vms", axis)
    calls = stub_predictor(monkeypatch, thermo)
    output = tmp_path / "result.md"
    status = call(thermo.main, ["--input", str(DATA / "thermo"), "--cu111", str(source),
                          "--output", str(output)])
    assert status == 0
    actual = call(next, (r for r in calls if r.name == "Cu111-ox1"))
    grid = 280. + .05*np.arange(901)
    counts = np.arange(1., 902.)
    if axis == "Kinetic Energy":
        grid, counts = (1253.6-grid)[::-1], counts[::-1]
    np.testing.assert_allclose(actual.be, grid, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(actual.counts, counts)
    assert actual.meta["hv"] == 1253.6 and actual.meta["original_axis"] == axis
    assert "转换一次" in output.read_text(encoding="utf-8")


@pytest.mark.parametrize("shift", [-1.4, 0., 2.3])
def test_phi_predictor_receives_plus_shift_copy_and_original_is_unchanged(shift):
    original = call(XPSRegion, "Cu2p", np.array([930., 931., 932.]), np.array([1., 4., 2.]), {"sample": "x"})
    before_be, before_counts, before_meta = original.be.copy(), original.counts.copy(), dict(original.meta)

    def predict(region):
        np.testing.assert_allclose(region.be, before_be+shift)
        np.testing.assert_array_equal(region.counts, before_counts)
        region.be[0], region.counts[0], region.meta["sample"] = -1., 99., "changed"
        return prediction()

    call(phi.predict_calibrated, SimpleNamespace(predict=predict), original, shift)
    np.testing.assert_array_equal(original.be, before_be)
    np.testing.assert_array_equal(original.counts, before_counts)
    assert original.meta == before_meta


@pytest.mark.parametrize("shift", [-.8, 0., 1.2])
def test_phi_main_uses_calibrated_predictor_and_custom_assets(shift, tmp_path, monkeypatch):
    spe = phi_files(tmp_path / "inputs")
    baseline = call(read_spe, spe)
    stub_identify(monkeypatch, shift)
    received, assets = [], []
    predictor = SimpleNamespace(predict=lambda r: received.append(r) or prediction())
    monkeypatch.setattr(phi.PhasePredictor, "load",
                        lambda model, refs: assets.append((model, refs)) or predictor)
    output = tmp_path / "nested" / "comparison.md"
    assert call(phi.main, ["--input", str(spe.parent), "--output", str(output),
                     "--model", str(tmp_path/"models"), "--refs", str(tmp_path/"refs")]) == 0
    np.testing.assert_allclose(received[0].be, baseline.be+shift)
    np.testing.assert_array_equal(received[0].counts, baseline.counts)
    assert assets == [(tmp_path/"models"/"cu2p", tmp_path/"refs"/"references-cu2p")]
    text = output.read_text(encoding="utf-8")
    assert "CNN+精修" not in text and "物理一致率" not in text and "0/0" not in text
    assert "配对：1；执行主比较：1" in text


@pytest.mark.parametrize("mode", ["none", "exception", "predict"])
def test_thermo_failure_keeps_following_cases_and_returns_nonzero(mode, tmp_path, monkeypatch):
    inputs = tmp_path / "input"
    for position in ("4", "5"):
        dest = inputs / position
        dest.mkdir(parents=True)
        shutil.copy2(DATA / "thermo/4/Group/Cu2p Scan.VGD", dest / "Cu2p Scan.VGD")
    source = vamas_file(tmp_path / "external.vms")

    def predict(region):
        if mode == "predict" and region.name == "P4·Cu2p":
            raise RuntimeError("predict-first-case")
        return prediction()

    calls = stub_predictor(monkeypatch, thermo, predict)

    def refinement(region, *args, **kwargs):
        if region.name == "P4·Cu2p":
            if mode == "none":
                return None
            if mode == "exception":
                raise RuntimeError("refine-first-case")
        return fitted()

    monkeypatch.setattr(thermo, "refine", refinement)
    output = tmp_path / "failure.md"
    assert call(thermo.main, ["--input", str(inputs), "--cu111", str(source),
                        "--output", str(output)]) == 1
    assert [r.name for r in calls] == ["P4·Cu2p", "P5·Cu2p", "Cu111-ox1"]
    text = output.read_text(encoding="utf-8")
    assert "| P5·Cu2p |" in text and "| Cu111-ox1 |" in text
    expected = {"none": "精修返回 None", "exception": "refine-first-case",
                "predict": "predict-first-case"}[mode]
    assert expected in text


def test_thermo_bad_vgd_is_recorded_and_good_file_continues(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs/"00bad.VGD").write_bytes(b"invalid")
    shutil.copy2(DATA/"thermo/4/Group/Cu2p Scan.VGD", inputs/"Cu2p Scan.VGD")
    source = vamas_file(tmp_path/"external.vms")
    calls = stub_predictor(monkeypatch, thermo)
    output = tmp_path/"bad.md"
    assert call(thermo.main, ["--input", str(inputs), "--cu111", str(source), "--output", str(output)]) == 1
    assert [r.name for r in calls] == ["Cu2p", "Cu111-ox1"]
    text = output.read_text(encoding="utf-8")
    assert "00bad.VGD | import |" in text and "| Cu2p |" in text


@pytest.mark.parametrize("module", [thermo, phi])
def test_empty_directory_is_not_success(module, tmp_path, monkeypatch):
    inputs = tmp_path/"empty"
    inputs.mkdir()
    output = tmp_path/"empty.md"
    args = ["--input", str(inputs), "--output", str(output)]
    if module is thermo:
        args += ["--cu111", str(vamas_file(tmp_path/"wrong.vms", species="Co"))]
    assert module.main(args) == 1
    text = output.read_text(encoding="utf-8")
    assert "主比较" in text or "主案例" in text


def test_co_missing_main_region_is_failure(tmp_path):
    source = co_file(tmp_path/"wrong.json", name="C1s")
    output = tmp_path/"wrong.md"
    assert call(co.main, ["--input", str(source), "--output", str(output)]) == 1
    assert "缺少预期 Co2p" in output.read_text(encoding="utf-8")


def test_co_empty_project_is_failure_with_saved_evidence(tmp_path):
    source = tmp_path/"empty.json"
    source.write_text('{"Core levels": {}}', encoding="utf-8")
    output = tmp_path/"empty.md"
    assert call(co.main, ["--input", str(source), "--output", str(output)]) == 1
    assert "import |" in output.read_text(encoding="utf-8")


@pytest.mark.parametrize("module", [co, thermo])
def test_model_and_reference_cli_paths_reach_loader(module, tmp_path, monkeypatch):
    stub_predictor(monkeypatch, module)
    assets = []
    predictor = SimpleNamespace(library=object(), predict=lambda region: prediction())
    monkeypatch.setattr(module.PhasePredictor, "load",
                        lambda model, refs: assets.append((model, refs)) or predictor)
    source = co_file(tmp_path/"co.json") if module is co else DATA/"thermo"
    args = ["--input", str(source), "--output", str(tmp_path/"out.md"),
            "--model", str(tmp_path/"models"), "--refs", str(tmp_path/"refs")]
    if module is thermo:
        args += ["--cu111", str(vamas_file(tmp_path/"external.vms"))]
    assert module.main(args) == 0
    assert assets == [(tmp_path/"models", tmp_path/"refs")]


@pytest.mark.parametrize("mode", ["success", "none", "exception"])
def test_co_real_input_custom_output_and_refinement_failure(mode, tmp_path, monkeypatch):
    source = co_file(tmp_path/"co.json")
    output = tmp_path/"nested"/"co.md"
    calls = stub_predictor(monkeypatch, co)

    def refinement(*args, **kwargs):
        if mode == "none":
            return None
        if mode == "exception":
            raise RuntimeError("co-refine-error")
        return fitted()

    monkeypatch.setattr(co, "refine", refinement)
    assert call(co.main, ["--input", str(source), "--output", str(output)]) == (0 if mode == "success" else 1)
    assert len(calls) == 1 and calls[0].name == "Co2p"
    text = output.read_text(encoding="utf-8")
    assert "| Co3O4 | 0.70" in text
    if mode != "success":
        assert ("精修返回 None" if mode == "none" else "co-refine-error") in text


def test_phi_parse_errors_remain_visible_and_later_case_executes(tmp_path, monkeypatch):
    inputs = tmp_path/"inputs"
    phi_files(inputs, stem="z-valid")
    (inputs/"a-bad.fit").write_bytes(b"bad mat")
    (inputs/"a-bad.spe").write_bytes(b"bad spe")
    stub_identify(monkeypatch)
    calls = stub_predictor(monkeypatch, phi)
    output = tmp_path/"result.md"
    assert call(phi.main, ["--input", str(inputs), "--output", str(output)]) == 1
    assert len(calls) == 1
    text = output.read_text(encoding="utf-8")
    assert "a-bad.fit | fit-parse |" in text and "a-bad.spe | spe-import |" in text
    assert "| Cu2p |" in text and "发现人工拟合：2；配对：1；执行主比较：1" in text


@pytest.mark.parametrize("mode", ["unpaired", "no-peaks", "cnn-error"])
def test_phi_missing_primary_evidence_or_execution_error_is_failure(mode, tmp_path, monkeypatch):
    inputs = tmp_path/"inputs"
    spe = phi_files(inputs)
    stub_identify(monkeypatch)
    if mode == "unpaired":
        spe.unlink()
    if mode == "no-peaks":
        monkeypatch.setattr(phi, "find_peaks", lambda *args, **kwargs: [])
    calls = stub_predictor(monkeypatch, phi)
    if mode == "cnn-error":
        def broken(*args):
            raise RuntimeError("cnn-model-unavailable")
        monkeypatch.setattr(phi.PhasePredictor, "load", broken)
    output = tmp_path/"result.md"
    assert call(phi.main, ["--input", str(inputs), "--output", str(output)]) == 1
    text = output.read_text(encoding="utf-8")
    expected = {"unpaired": "目录缺少原始 SPE", "no-peaks": "无有效主比较行",
                "cnn-error": "cnn-model-unavailable"}[mode]
    assert expected in text


def test_phi_non_cnn_region_is_explicitly_not_applicable(tmp_path, monkeypatch):
    inputs = tmp_path/"inputs"
    phi_files(inputs, name="C1s")
    stub_identify(monkeypatch)
    calls = stub_predictor(monkeypatch, phi)
    output = tmp_path/"result.md"
    assert call(phi.main, ["--input", str(inputs), "--output", str(output)]) == 0
    assert not calls
    text = output.read_text(encoding="utf-8")
    assert "不适用：配对区域中没有适用的 CNN 族" in text
    assert "0/0" not in text and "物理一致率" not in text


def test_phi_ac_error_does_not_abort_valid_fit(tmp_path, monkeypatch):
    inputs = tmp_path/"inputs"
    phi_files(inputs)
    (inputs/"bad.txt").write_text("Atomic Concentration Table\ntruncated", encoding="utf-8")
    stub_identify(monkeypatch)
    calls = stub_predictor(monkeypatch, phi)
    output = tmp_path/"result.md"
    assert call(phi.main, ["--input", str(inputs), "--output", str(output)]) == 1
    assert len(calls) == 1
    assert "bad.txt | ac-table |" in output.read_text(encoding="utf-8")

