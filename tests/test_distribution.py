"""完整模块/运行资产分发及有失败语义的运行探针。"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import tomllib

import numpy as np
import pytest
from setuptools import Distribution, find_packages
from setuptools.command.build_py import build_py

from autoxps import runtime_probe
from contracts import call, raises
from test_packaging import _shipped_documents

ROOT = Path(__file__).resolve().parents[1]
DSET_RESOURCES = {f"src/autoxps/core/importers/{name}" for name in
                  ("kratos_dset_schema.py", "kratos_dset_NOTICE.txt", "kratos_dset_LGPL-2.1.txt")}
GUIDE_DOCUMENTS = frozenset(_shipped_documents())  # AutoXPS.spec 的 DOCS：使用指南及其链接到的文档


def _config():
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_distribution_declares_every_source_package_and_direct_dependencies():
    config = _config()
    expected = set(find_packages(str(ROOT / "src"))) | {"autoxps.data", "autoxps_vamas"}
    assert set(config["tool"]["setuptools"]["packages"]) == expected
    assert {"olefile", "six"} <= set(config["project"]["dependencies"])
    assert config["project"]["version"] == "0.1.0"  # 元数据保持，用户界面仍不展示版本号。


def test_wheel_resource_selection_has_models_not_training_data(monkeypatch):
    monkeypatch.chdir(ROOT)
    config = _config()["tool"]["setuptools"]
    dist = Distribution({"name": "autoxps", "packages": config["packages"],
                         "package_dir": config["package-dir"],
                         "package_data": config["package-data"],
                         "include_package_data": config["include-package-data"]})
    dist.script_name = "setup.py"
    command = build_py(dist)
    command.ensure_finalized()
    command.manifest_files = {}
    modules = {f"{package}.{name}" for package, name, path in command.find_all_modules()}
    expected = {".".join(path.relative_to(ROOT / "src").with_suffix("").parts)
                for path in (ROOT / "src" / "autoxps").rglob("*.py")}
    assert expected <= modules
    selected = {Path(path).as_posix() for path in command.find_data_files("autoxps.data", "data")}
    for family in ("co2p", "cu2p", "fe2p"):
        assert {f"data/models/{family}/best.pt", f"data/models/{family}/best.json"} <= selected
    assert {"data/assets/app.ico", "data/assets/splash.png", "data/knowledge/元素XPS知识库.md",
            "data/references/NOTICE", "data/knowledge/NOTICE"} <= selected
    assert not any("datasets" in path or "thermo_identify" in path or path.endswith("log.csv") for path in selected)
    assert command.get_package_dir("autoxps.data") == "data"
    assert {Path(path).as_posix() for path in command.find_data_files("autoxps_vamas", "autoxps_vamas")} == {"autoxps_vamas/NOTICE"}
    assert {"LICENSE", "LICENSE-NOTICES.md", "autoxps_vamas/NOTICE"} <= set(config["license-files"])
    assert {path for path in DSET_RESOURCES if path.endswith(".txt")} <= set(config["license-files"])


def test_installed_package_resources_take_precedence_over_source_layout(monkeypatch, tmp_path):
    from autoxps import paths

    package = tmp_path / "site-packages" / "autoxps"
    (package / "data" / "models").mkdir(parents=True)
    monkeypatch.setattr(paths, "__file__", str(package / "paths.py"))
    assert call(paths.app_root) == package
    assert call(paths.data_path, "models") == package / "data" / "models"


def _spec_tree(directory):
    (directory / "pyproject.toml").write_text((ROOT / "pyproject.toml").read_text(encoding="utf-8"), encoding="utf-8")
    files = {"LICENSE", "LICENSE-NOTICES.md", "autoxps_vamas/NOTICE", "data/assets/app.ico",
             "data/assets/splash.png", "data/knowledge/元素XPS知识库.md", "data/knowledge/NOTICE",
             "data/references/ref.txt", "data/references-cu2p/ref.txt", "data/references-fe2p/ref.txt"}
    files.update(DSET_RESOURCES)
    files.update(GUIDE_DOCUMENTS)
    for family in ("co2p", "cu2p", "fe2p"):
        files.update({f"data/models/{family}/best.json", f"data/models/{family}/best.pt"})
    for filename in files:
        path = directory / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("probe asset", encoding="utf-8")
    return files


def _execute_spec(directory):
    def analysis(*args, **kwargs):
        return SimpleNamespace(pure=[], scripts=[], binaries=[], datas=kwargs["datas"])

    context = {"SPECPATH": str(directory), "Analysis": analysis,
               "PYZ": lambda *args, **kwargs: None, "EXE": lambda *args, **kwargs: None,
               "COLLECT": lambda *args, **kwargs: None}
    exec(compile((ROOT / "AutoXPS.spec").read_text(encoding="utf-8"), "AutoXPS.spec", "exec"), context)
    return context


def test_frozen_spec_selects_runtime_assets_and_licenses(tmp_path):
    _spec_tree(tmp_path)
    private = tmp_path / "tests/data/thermo_identify/private.VGD"
    private.parent.mkdir(parents=True)
    private.write_bytes(b"private fixture must not enter release")
    output = call(_execute_spec, tmp_path)
    sources = {Path(source).relative_to(tmp_path).as_posix() for source, _ in output["datas"]}
    assert {"LICENSE", "LICENSE-NOTICES.md", "autoxps_vamas/NOTICE"} <= sources
    assert DSET_RESOURCES <= sources
    for resource in DSET_RESOURCES:
        assert (str(tmp_path / resource), "autoxps/core/importers") in output["datas"]
    assert (str(tmp_path / "LICENSE"), ".") in output["datas"]
    assert not any("datasets" in name or "thermo_identify" in name for name in sources)
    assert "data/models/fe2p/best.pt" in sources
    assert GUIDE_DOCUMENTS <= sources  # “帮助 → 使用指南”读的文档随程序分发，目录布局与仓库一致
    for document in GUIDE_DOCUMENTS:
        assert (str(tmp_path / document), str(Path(document).parent)) in output["datas"]


@pytest.mark.parametrize("missing", ["LICENSE", "data/models/fe2p/best.pt", "data/assets/splash.png",
                                    "data/knowledge/元素XPS知识库.md", "data/references-cu2p/ref.txt",
                                    "docs/public/user-guide.md", *sorted(DSET_RESOURCES)])
def test_frozen_spec_refuses_missing_required_assets(tmp_path, missing):
    _spec_tree(tmp_path)
    (tmp_path / missing).unlink()
    raises(FileNotFoundError, _execute_spec, tmp_path, match="必需")


def test_runtime_probe_runs_all_real_paths_without_raw_spectra(monkeypatch):
    from autoxps.ml.predict import PhasePredictor
    from autoxps.sim.backends.nap import imfp_nm

    requested = []
    predict = PhasePredictor.predict
    def recording(self, region, n_mc=20):
        requested.append(n_mc)
        return predict(self, region, n_mc=n_mc)
    monkeypatch.setattr(PhasePredictor, "predict", recording)
    report = call(runtime_probe.collect_runtime_checks)
    assert report["passed"] is True, report["errors"]
    assert set(report["checks"]) == {"model_co2p", "model_cu2p", "model_fe2p", "knowledge", "vamas", "nap"}
    for family in ("co2p", "cu2p", "fe2p"):
        check = report["checks"][f"model_{family}"]
        assert check["passed"] is True
        refinement = check["values"]["refinement"]
        assert refinement["r_squared"] >= 0.95
        assert refinement["fraction_basis"] == "raw_reference"
        assert np.isfinite(refinement["fwhm_eV"])
        assert refinement["fwhm_eV"] == refinement["legacy_sigma_eV"]
        assert check["values"]["cnn_fraction_sum"] == pytest.approx(1.0, abs=1e-6)
        assert check["values"]["mc_samples"] == 5  # 报告写明的采样数
    assert requested == [5, 5, 5]  # 与实际向 CNN 请求的一致
    knowledge = report["checks"]["knowledge"]["values"]
    assert knowledge["be_measured"] == pytest.approx(284.8)
    assert knowledge["shift_applied"] == pytest.approx(-0.5, abs=1e-6)  # 合成峰在 285.3：自动校准移动了 0.5 eV
    assert report["checks"]["vamas"]["values"] == {"regions": 1, "points": 5, "peak_be": 284.8}
    nap = report["checks"]["nap"]["values"]
    assert set(nap) == {"gas", "pressure_mbar", "distance_mm", "imfp_nm", "scattering_fraction"}
    assert (nap["gas"], nap["pressure_mbar"], nap["distance_mm"]) == ("He", 1.0, 0.3)  # 写明实际计算用的条件
    assert nap["imfp_nm"] == pytest.approx(imfp_nm("He", 1.0))
    assert nap["scattering_fraction"] == pytest.approx(0.0320521612853)
    encoded = json.dumps(report, allow_nan=False, ensure_ascii=False)
    assert "不代表独立样品" in encoded
    assert '"counts"' not in encoded and '"spectrum"' not in encoded


@pytest.mark.parametrize("regions,message", [
    ([], "区域数错误"),
    ([SimpleNamespace(name="O1s", n_points=5, be=np.array([283.8, 284.3, 284.8, 285.3, 285.8]),
                     counts=np.array([10, 30, 50, 30, 10]))], "区域或点数错误"),
    ([SimpleNamespace(name="C1s", n_points=4, be=np.array([283.8, 284.3, 284.8, 285.3]),
                      counts=np.array([10, 30, 50, 30]))], "区域或点数错误"),
    ([SimpleNamespace(name="C1s", n_points=5, be=np.array([283.9, 284.4, 284.9, 285.4, 285.9]),
                      counts=np.array([10, 30, 50, 30, 10]))], "能量轴错误"),
    ([SimpleNamespace(name="C1s", n_points=5, be=np.array([283.8, 284.3, 284.8, 285.3, 285.8]),
                      counts=np.array([10, 30, 60, 30, 10]))], "计数错误"),
])
def test_probe_vamas_check_rejects_wrong_region_axis_or_counts(monkeypatch, regions, message):
    """自检的否决条件要真的会否决：读回的区域、点数、能量轴或计数任何一项不对都不能算通过。"""
    from autoxps.core import importers

    monkeypatch.setattr(importers, "sniff_and_import", lambda path: regions)
    raises(ValueError, runtime_probe._check_vamas, match=message)


def test_probe_knowledge_check_rejects_incomplete_library_or_a_misplaced_peak(monkeypatch):
    from autoxps.identify import engine
    from autoxps.knowledge.textbook import TextbookKB

    results = []
    monkeypatch.setattr(engine, "identify_all", lambda regions, kb: results)
    report = SimpleNamespace(best=object(), be_measured=284.8, shift_applied=-0.5, region="C1s")
    elements = len(call(TextbookKB.load).elements)
    results[:] = [report]
    assert call(runtime_probe._check_knowledge) == {
        "elements": elements, "region": "C1s", "be_measured": 284.8, "shift_applied": -0.5}
    for reports, message in (([], "未返回一个区域"),
                             ([SimpleNamespace(best=None, be_measured=None, shift_applied=0., region="C1s")],
                              "没有候选"),
                             ([SimpleNamespace(best=object(), be_measured=285.0, shift_applied=0., region="C1s")],
                              "自动校准未生效")):
        results[:] = reports
        raises(ValueError, runtime_probe._check_knowledge, match=message)
    results[:] = [report]
    monkeypatch.setattr(TextbookKB, "load", lambda: SimpleNamespace(elements=[]))
    raises(ValueError, runtime_probe._check_knowledge, match="加载不完整")


def test_probe_knowledge_check_accepts_a_library_of_exactly_sixty_elements(monkeypatch):
    """“加载不完整”的门槛是 60 个元素：恰好 60 个算完整。门槛被抬高一个就会把完整的库拒掉。"""
    from autoxps.identify import engine
    from autoxps.knowledge.textbook import TextbookKB

    report = SimpleNamespace(best=object(), be_measured=284.8, shift_applied=0., region="C1s")
    monkeypatch.setattr(engine, "identify_all", lambda regions, kb: [report])
    monkeypatch.setattr(TextbookKB, "load", lambda: SimpleNamespace(elements=[object()] * 60))
    assert call(runtime_probe._check_knowledge)["elements"] == 60


def test_probe_nap_check_rejects_a_loss_curve_that_is_not_normalised(monkeypatch):
    from autoxps.sim.backends import nap

    monkeypatch.setattr(nap, "loss_curve", lambda gas: np.array([.5, .4]))
    raises(ValueError, runtime_probe._check_nap, match="未归一化")


def test_probe_model_check_rejects_a_negative_cnn_spread(monkeypatch):
    from autoxps.ml.predict import PhasePredictor

    predict = PhasePredictor.predict
    def negative(self, region, n_mc=20):
        result = predict(self, region, n_mc=n_mc)
        result["std"] = np.asarray(result["std"]).copy()
        result["std"][0] = -1e-3
        return result
    monkeypatch.setattr(PhasePredictor, "predict", negative)
    raises(ValueError, runtime_probe._check_model, "co2p", match="CNN 标准差无效")


def test_probe_recomputed_r_squared_comes_from_the_actual_peak_and_residual():
    region = call(runtime_probe.XPSRegion, "reference", [1., 2., 3.], [0., 6., 0.])
    fitted = SimpleNamespace(normalization_peak=6., model_curve=np.array([0., .5, 0.]))  # 模型只有峰高的一半
    assert call(runtime_probe._reference_r_squared, fitted, region, region.be) == pytest.approx(1 - 9 / 24)
    tiny = call(runtime_probe.XPSRegion, "tiny", [1., 2., 3.], [0., .5, 0.])  # 计数不足 1 仍是有变化的参考谱
    fitted = SimpleNamespace(normalization_peak=.5, model_curve=np.array([0., .5, 0.]))
    assert call(runtime_probe._reference_r_squared, fitted, tiny, tiny.be) == pytest.approx(1 - (1 / 16) / (1 / 6))


@pytest.mark.parametrize("values", [[0.5], [float("nan"), 0.5], [-0.1, 1.1], [0.2, 0.2], [1.0000005, 0.0],
                                    [0.999998, 0.0]])
def test_probe_rejects_invalid_fraction_contract(values):
    raises(ValueError, runtime_probe._fractions_contract, values, 2)


@pytest.mark.parametrize("values", [[1.0, 0.0], [0.9999998, 0.0], [.35, .65]])
def test_probe_accepts_fractions_at_the_sum_tolerance_edge(values):
    call(runtime_probe._fractions_contract, values, 2)


@pytest.mark.parametrize("change,message", [
    ({"phases": ["A", "C"]}, "精修相标签错配"),
    ({"fractions": np.array([0.5, 0.6])}, "相分数之和不为 1"),
    ({"model_curve": np.zeros(3)}, "精修曲线长度错误"),
    ({"r_squared": float("nan")}, "精修报告 R² 越界"),
    ({"r_squared": 0.1}, "精修报告 R² 越界"),
    ({"r_squared": 2.0}, "精修报告 R² 越界"),
    ({"r_squared": 0.98}, "报告 R² 与独立重算不一致"),
    ({"model_curve": np.zeros(2)}, "参考自检重算 R² 未达标"),
    ({"normalization_peak": float("inf")}, "精修恢复计数尺度无效"),
    ({"normalization_peak": float("nan")}, "精修恢复计数尺度无效"),
    ({"normalization_peak": 0}, "精修恢复计数尺度无效"),
    ({"normalization_peak": 100}, "与实际参考峰高不符"),
    ({"normalization_peak": 10 + 1e-6}, "与实际参考峰高不符"),
    ({"grid": np.array([2.0, 3.0])}, "精修能量网格错配"),
    ({"model_curve": np.array([np.nan, 1.0])}, "精修曲线包含非有限值"),
])
def test_probe_rejects_broken_refinement(change, message):
    fields = dict(phases=["A", "B"], fractions=np.array([0.4, 0.6]), grid=np.array([1.0, 2.0]),
                  model_curve=np.array([0.2, 1.0]), r_squared=1.0, normalization_peak=10.0,
                  fraction_basis="raw_reference", fwhm_eV=0.3, sigma_eV=0.3)
    fields.update(change)
    region = call(runtime_probe.XPSRegion, "reference", [1.0, 2.0], [2.0, 10.0])
    refined = SimpleNamespace(**fields)
    raises(ValueError, runtime_probe._check_refined, refined, ["A", "B"], region.be, region, match=message)


def test_runtime_probe_reports_missing_models_and_continues_other_checks(monkeypatch, tmp_path):
    for family in ("co2p", "cu2p", "fe2p"):
        monkeypatch.setitem(runtime_probe.MODEL_FAMILIES, family, (tmp_path / family, tmp_path / "refs"))
    report = call(runtime_probe.collect_runtime_checks)
    assert report["passed"] is False
    assert len(report["errors"]) == 3
    assert all("FileNotFoundError" in error for error in report["errors"])
    assert report["checks"]["knowledge"]["passed"] is True
    assert report["checks"]["vamas"]["passed"] is True
    assert report["checks"]["nap"]["passed"] is True


def test_probe_refinement_none_is_failure():
    region = call(runtime_probe.XPSRegion, "reference", [1.0, 2.0], [2.0, 10.0])
    raises(ValueError, runtime_probe._check_refined, None, ["A"], region.be, region, match="未收敛")


def test_strong_entry_probe_writes_failure_and_returns_nonzero(monkeypatch, tmp_path):
    from autoxps import __main__ as entry

    out = tmp_path / "failed.json"
    monkeypatch.setenv("AUTOXPS_PROBE", str(out))
    monkeypatch.setenv("AUTOXPS_VERIFY_RUNTIME", "1")
    monkeypatch.setattr(runtime_probe, "collect_runtime_checks", lambda: {"passed": False, "errors": ["broken model"]})
    error = raises(SystemExit, entry._post_show, None, 3.0)
    assert error.code == 1
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert report["runtime"]["errors"] == ["broken model"]


def test_missing_visual_asset_cannot_pass_even_if_runtime_checks_pass(monkeypatch, tmp_path):
    from autoxps import __main__ as entry, paths

    monkeypatch.setenv("AUTOXPS_VERIFY_RUNTIME", "1")
    monkeypatch.setattr(paths, "asset_path", lambda name: tmp_path / name)
    monkeypatch.setattr(runtime_probe, "collect_runtime_checks", lambda: {"passed": True, "errors": []})
    report = call(entry._write_probe, str(tmp_path / "missing.json"))
    assert report["passed"] is False and report["icon"] is False


def test_probe_optional_switch_and_smoke_exit(monkeypatch):
    from autoxps import __main__ as entry

    monkeypatch.delenv("AUTOXPS_PROBE", raising=False)
    monkeypatch.delenv("AUTOXPS_EXIT_AFTER_SHOW", raising=False)
    assert call(entry._post_show, None, 3.0) is None
    monkeypatch.setenv("AUTOXPS_EXIT_AFTER_SHOW", "1")
    error = raises(SystemExit, entry._post_show, None, 3.0)
    assert error.code == 0
