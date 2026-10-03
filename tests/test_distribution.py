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

ROOT = Path(__file__).resolve().parents[1]
DSET_RESOURCES = {f"src/autoxps/core/importers/{name}" for name in
                  ("kratos_dset_schema.py", "kratos_dset_NOTICE.txt", "kratos_dset_LGPL-2.1.txt")}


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
    assert paths.app_root() == package
    assert paths.data_path("models") == package / "data" / "models"


def _spec_tree(directory):
    (directory / "pyproject.toml").write_text((ROOT / "pyproject.toml").read_text(encoding="utf-8"), encoding="utf-8")
    files = {"LICENSE", "LICENSE-NOTICES.md", "autoxps_vamas/NOTICE", "data/assets/app.ico",
             "data/assets/splash.png", "data/knowledge/元素XPS知识库.md", "data/knowledge/NOTICE",
             "data/references/ref.txt", "data/references-cu2p/ref.txt", "data/references-fe2p/ref.txt"}
    files.update(DSET_RESOURCES)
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
    output = _execute_spec(tmp_path)
    sources = {Path(source).relative_to(tmp_path).as_posix() for source, _ in output["datas"]}
    assert {"LICENSE", "LICENSE-NOTICES.md", "autoxps_vamas/NOTICE"} <= sources
    assert DSET_RESOURCES <= sources
    for resource in DSET_RESOURCES:
        assert (str(tmp_path / resource), "autoxps/core/importers") in output["datas"]
    assert (str(tmp_path / "LICENSE"), ".") in output["datas"]
    assert not any("datasets" in name or "thermo_identify" in name for name in sources)
    assert "data/models/fe2p/best.pt" in sources


@pytest.mark.parametrize("missing", ["LICENSE", "data/models/fe2p/best.pt", "data/assets/splash.png",
                                    "data/knowledge/元素XPS知识库.md", "data/references-cu2p/ref.txt",
                                    *sorted(DSET_RESOURCES)])
def test_frozen_spec_refuses_missing_required_assets(tmp_path, missing):
    _spec_tree(tmp_path)
    (tmp_path / missing).unlink()
    with pytest.raises(FileNotFoundError, match="必需"):
        _execute_spec(tmp_path)


def test_runtime_probe_runs_all_real_paths_without_raw_spectra():
    report = runtime_probe.collect_runtime_checks()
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
    assert report["checks"]["knowledge"]["values"]["be_measured"] == pytest.approx(284.8)
    assert report["checks"]["vamas"]["values"]["points"] == 5
    assert report["checks"]["nap"]["values"]["scattering_fraction"] == pytest.approx(0.0320521612853)
    encoded = json.dumps(report, allow_nan=False, ensure_ascii=False)
    assert "不代表独立样品" in encoded
    assert '"counts"' not in encoded and '"spectrum"' not in encoded


def test_runtime_probe_reports_missing_models_and_continues_other_checks(monkeypatch, tmp_path):
    for family in ("co2p", "cu2p", "fe2p"):
        monkeypatch.setitem(runtime_probe.MODEL_FAMILIES, family, (tmp_path / family, tmp_path / "refs"))
    report = runtime_probe.collect_runtime_checks()
    assert report["passed"] is False
    assert len(report["errors"]) == 3
    assert all("FileNotFoundError" in error for error in report["errors"])
    assert report["checks"]["knowledge"]["passed"] is True
    assert report["checks"]["vamas"]["passed"] is True
    assert report["checks"]["nap"]["passed"] is True


@pytest.mark.parametrize("values", [[0.5], [float("nan"), 0.5], [-0.1, 1.1], [0.2, 0.2]])
def test_probe_rejects_invalid_fraction_contract(values):
    with pytest.raises(ValueError):
        runtime_probe._fractions_contract(values, 2)


@pytest.mark.parametrize("change", [{"r_squared": float("nan")}, {"r_squared": 0.1}, {"r_squared": 2.0},
                                   {"r_squared": 0.98}, {"model_curve": np.zeros(2)},
                                   {"normalization_peak": float("inf")}, {"normalization_peak": 0},
                                   {"normalization_peak": 100},
                                   {"grid": np.array([2.0, 3.0])}, {"model_curve": np.array([np.nan, 1.0])}])
def test_probe_rejects_broken_refinement(change):
    fields = dict(phases=["A", "B"], fractions=np.array([0.4, 0.6]), grid=np.array([1.0, 2.0]),
                  model_curve=np.array([0.2, 1.0]), r_squared=1.0, normalization_peak=10.0,
                  fraction_basis="raw_reference", fwhm_eV=0.3, sigma_eV=0.3)
    fields.update(change)
    with pytest.raises(ValueError):
        region = runtime_probe.XPSRegion("reference", [1.0, 2.0], [2.0, 10.0])
        runtime_probe._check_refined(SimpleNamespace(**fields), ["A", "B"], region.be, region)


def test_probe_refinement_none_is_failure():
    with pytest.raises(ValueError, match="未收敛"):
        region = runtime_probe.XPSRegion("reference", [1.0, 2.0], [2.0, 10.0])
        runtime_probe._check_refined(None, ["A"], region.be, region)


def test_strong_entry_probe_writes_failure_and_returns_nonzero(monkeypatch, tmp_path):
    from autoxps import __main__ as entry

    out = tmp_path / "failed.json"
    monkeypatch.setenv("AUTOXPS_PROBE", str(out))
    monkeypatch.setenv("AUTOXPS_VERIFY_RUNTIME", "1")
    monkeypatch.setattr(runtime_probe, "collect_runtime_checks", lambda: {"passed": False, "errors": ["broken model"]})
    with pytest.raises(SystemExit) as error:
        entry._post_show(None, 3.0)
    assert error.value.code == 1
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert report["runtime"]["errors"] == ["broken model"]


def test_missing_visual_asset_cannot_pass_even_if_runtime_checks_pass(monkeypatch, tmp_path):
    from autoxps import __main__ as entry, paths

    monkeypatch.setenv("AUTOXPS_VERIFY_RUNTIME", "1")
    monkeypatch.setattr(paths, "asset_path", lambda name: tmp_path / name)
    monkeypatch.setattr(runtime_probe, "collect_runtime_checks", lambda: {"passed": True, "errors": []})
    report = entry._write_probe(str(tmp_path / "missing.json"))
    assert report["passed"] is False and report["icon"] is False


def test_probe_optional_switch_and_smoke_exit(monkeypatch):
    from autoxps import __main__ as entry

    monkeypatch.delenv("AUTOXPS_PROBE", raising=False)
    monkeypatch.delenv("AUTOXPS_EXIT_AFTER_SHOW", raising=False)
    assert entry._post_show(None, 3.0) is None
    monkeypatch.setenv("AUTOXPS_EXIT_AFTER_SHOW", "1")
    with pytest.raises(SystemExit) as error:
        entry._post_show(None, 3.0)
    assert error.value.code == 0
