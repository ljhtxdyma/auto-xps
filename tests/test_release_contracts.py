"""发行探针的结果语义，以及私人识别夹具的完整性与可搬移性。"""
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from autoxps import runtime_probe
from autoxps.core.context import sample_key
from autoxps.core.importers import sniff_and_import
from autoxps.core.model import XPSRegion

FIXTURES = Path(__file__).resolve().parent / "data/thermo_identify"


def _valid_refinement():
    return SimpleNamespace(
        phases=["A", "B"], fractions=np.array([0.4, 0.6]), grid=np.array([1.0, 2.0]),
        model_curve=np.array([0.2, 1.0]), r_squared=1.0, normalization_peak=10.0,
        fraction_basis="raw_reference", fwhm_eV=0.3, sigma_eV=0.3,
    )


def _check_refinement(refined):
    region = XPSRegion("reference", [1.0, 2.0], [2.0, 10.0])
    return runtime_probe._check_refined(refined, ["A", "B"], region.be, region)


def test_probe_emits_raw_basis_and_unchanged_fwhm_legacy_alias():
    values = _check_refinement(_valid_refinement())
    assert values["fraction_basis"] == "raw_reference"
    assert values["fwhm_eV"] == values["legacy_sigma_eV"] == 0.3
    assert values["r_squared"] == 1.0


@pytest.mark.parametrize("basis", [None, "peak_normalized_reference", "unknown"])
def test_probe_refuses_legacy_missing_or_unknown_fraction_basis(basis):
    refined = _valid_refinement()
    if basis is None:
        del refined.fraction_basis
    else:
        refined.fraction_basis = basis
    with pytest.raises(ValueError, match="基准"):
        _check_refinement(refined)


@pytest.mark.parametrize("change", [
    {"fwhm_eV": float("nan")}, {"fwhm_eV": float("inf")},
    {"sigma_eV": float("nan")}, {"sigma_eV": float("inf")},
    {"fwhm_eV": 0.3 * 2.3548}, {"sigma_eV": 0.3 / 2.3548},
])
def test_probe_refuses_nonfinite_or_reinterpreted_width(change):
    refined = _valid_refinement()
    refined.__dict__.update(change)
    with pytest.raises(ValueError, match="展宽|FWHM"):
        _check_refinement(refined)


@pytest.mark.parametrize("field", ["fwhm_eV", "sigma_eV"])
def test_probe_refuses_missing_width_fields(field):
    refined = _valid_refinement()
    delattr(refined, field)
    with pytest.raises(ValueError, match="展宽"):
        _check_refinement(refined)


def test_private_thermo_manifest_is_complete_and_matches_every_file():
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    entries = manifest["files"]
    assert manifest["schema_version"] == 1
    assert manifest["file_count"] == len(entries) == 38
    assert manifest["total_size_bytes"] == sum(e["size_bytes"] for e in entries) == 548352
    paths = [e["fixture_path"] for e in entries]
    assert len(set(paths)) == len(paths)
    assert len({e["source_workspace_path"] for e in entries}) == 38
    actual = {p.relative_to(FIXTURES).as_posix() for p in FIXTURES.rglob("*") if p.is_file()}
    assert actual == set(paths) | {"NOTICE", "manifest.json"}
    for entry in entries:
        relative = PurePosixPath(entry["fixture_path"])
        assert not relative.is_absolute() and ".." not in relative.parts
        assert relative.suffix.lower() == ".vgd"
        assert entry["source_workspace_path"] == (PurePosixPath("Experiment") / relative).as_posix()
        data = (FIXTURES / relative).read_bytes()
        assert len(data) == entry["size_bytes"]
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]


def test_relocated_private_thermo_import_retains_position_and_sample_identity(tmp_path):
    relocated = tmp_path / "different workspace" / "thermo spectra"
    shutil.copytree(FIXTURES, relocated)
    regions = sniff_and_import(relocated)
    assert len(regions) == 38
    assert Counter(r.name.split("·", 1)[0] for r in regions) == {
        "P4": 8, "P5": 6, "P6": 7, "P7": 6, "P8": 8, "P13": 3,
    }
    assert {"P5·Cu2p", "P5·CuLM2", "P8·Cu2p", "P8·CuLM2", "P4·Zr3d"} <= {r.name for r in regions}
    groups = {}
    for region in regions:
        position = region.name.split("·", 1)[0]
        groups.setdefault(position, set()).add(sample_key(region))
        assert Path(region.meta["source_path"]).is_relative_to(relocated)
        assert Path(region.meta["import_source"]) == relocated
    assert all(len(keys) == 1 for keys in groups.values())
    assert len(set.union(*groups.values())) == 6
