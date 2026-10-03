"""样本身份、真实来源及样本级荷电/辅助谱隔离回归。"""
from pathlib import Path

import numpy as np
import pytest

from autoxps.core.context import bind_source, effective_shift, sample_key, sample_label
from autoxps.core.importers import sniff_and_import
from autoxps.core.model import XPSRegion
from autoxps.identify.engine import identify_all
from autoxps.knowledge.textbook import TextbookKB


def _peak(name, center, **meta):
    be = np.linspace(center - 5, center + 5, 201)
    return XPSRegion(
        name=name, be=be, counts=1000 * np.exp(-((be - center) / 0.5) ** 2) + 10,
        meta=meta,
    )


def _two_samples(tmp_path):
    first_path, second_path = tmp_path / "a.json", tmp_path / "b.json"
    first = [bind_source(_peak(name, center), first_path) for name, center in [
        ("C1s", 285.8), ("Cu2p", 933.6), ("CuLM2", 571.0), ("O1s", 531.5),
    ]]
    second = [bind_source(_peak(name, center), second_path) for name, center in [
        ("C1s", 286.8), ("Cu2p", 934.6),
    ]]
    return first, second


def test_unassigned_identity_and_explicit_sample_id_priority():
    bare = _peak("Cu2p", 932.6)
    assert sample_key(bare) == "_unassigned"
    assert sample_label(bare) == "未分组样本"
    bare.name = "P4·Cu2p"
    assert sample_key(bare) == "_unassigned"
    assert sample_key(_peak("Cu2p", 932.6, hv=1486.6)) == "_unassigned"
    bare.meta.update(sample_id="user-assigned", source="other.vms", group="elsewhere")
    assert sample_key(bare) == "user-assigned"


def test_bind_preserves_actual_vgd_source_and_position_groups(tmp_path):
    project = tmp_path / "Experiment.vgx"
    source = tmp_path / "4" / "Group" / "Cu2p Scan.VGD"
    cu = _peak("P4·Cu2p", 932.6, source=str(source), origin="Thermo VGD")
    assert bind_source(cu, project) is cu
    assert cu.meta["source"] == str(source)
    assert cu.meta["source_path"] == str(source.resolve())
    assert cu.meta["import_source"] == str(project.resolve())
    old_key = sample_key(cu)
    bind_source(cu, tmp_path)
    assert sample_key(cu) == old_key
    assert cu.meta["source_path"] == str(source.resolve())
    same = bind_source(_peak("C1s", 285.8, source=str(source.with_name("C1s Scan.VGD"))), project)
    other = bind_source(_peak("P5·Cu2p", 932.6, source=str(tmp_path / "5" / "Group" / source.name)), project)
    assert sample_key(cu) == sample_key(same)
    assert sample_key(cu) != sample_key(other)
    assert sample_label(same) == "Experiment · P4"
    assert "P4" in sample_label(cu) and "P5" in sample_label(other)


@pytest.mark.parametrize("suffix", [".json", ".xlsx", ".xlsm"])
def test_multiregion_json_and_workbooks_group_by_file(tmp_path, suffix):
    path = tmp_path / ("sample" + suffix)
    carbon = bind_source(_peak("P1·C1s", 284.8, group="first"), path)
    copper = bind_source(_peak("P2·Cu2p", 932.6, group="second"), path)
    assert sample_key(carbon) == sample_key(copper)
    assert sample_label(carbon) == "sample"


def test_vamas_group_and_generic_independent_files_are_not_conflated(tmp_path):
    path = tmp_path / "sample.vms"
    first = bind_source(_peak("C1s", 284.8, origin="VAMAS", group="spot-a"), path)
    paired = bind_source(_peak("Cu2p", 932.6, origin="VAMAS", group="spot-a"), path)
    second = bind_source(_peak("Cu2p", 932.6, origin="VAMAS", group="spot-b"), path)
    assert sample_key(first) == sample_key(paired)
    assert sample_key(first) != sample_key(second)
    assert sample_label(first) == "sample · spot-a"
    carbon_file = bind_source(_peak("C1s", 284.8), tmp_path / "C1s.csv")
    copper_file = bind_source(_peak("Cu2p", 932.6), tmp_path / "Cu2p.csv")
    assert sample_key(carbon_file) != sample_key(copper_file)
    assert "source" not in carbon_file.meta
    assert sample_label(carbon_file) == "C1s"


def test_position_and_group_tags_are_distinct_without_explicit_ids(tmp_path):
    source = str(tmp_path / "combined.txt")
    first = _peak("P4·C1s", 284.8, source=source)
    paired = _peak("P4·Cu2p", 932.6, source=source)
    other = _peak("P5·Cu2p", 932.6, source=source)
    assert sample_key(first) == sample_key(paired)
    assert sample_key(first) != sample_key(other)
    other.meta["position"] = "P4"
    assert sample_key(first) == sample_key(other)
    assert sample_label(first) == "combined · P4"
    grouped = _peak("Cu2p", 932.6, group="group without source")
    assert sample_key(grouped) != "_unassigned"


def test_bind_source_preserves_explicit_identity_and_preferred_source_path(tmp_path):
    actual = tmp_path / "actual.csv"
    region = _peak("Cu2p", 932.6, source="legacy.csv", source_path=str(actual), sample_id="named")
    bind_source(region, tmp_path / "session-directory")
    assert region.meta["source"] == "legacy.csv"
    assert region.meta["source_path"] == str(actual)
    assert sample_key(region) == "named"


def test_identify_all_uses_only_own_samples_carbon_auger_and_elements(tmp_path):
    first, second = _two_samples(tmp_path)
    regions = [first[0], second[0], second[1], first[2], first[3], first[1]]
    originals = [region.be.copy() for region in regions]
    reports = identify_all(regions, TextbookKB.load())
    assert [(rep.region, rep.source) for rep in reports] == [
        (region.name, region.meta["source_path"]) for region in regions if region.name != "CuLM2"
    ]
    for report in reports:
        expected = -1.0 if report.source == first[0].meta["source_path"] else -2.0
        assert report.shift_applied == pytest.approx(expected, abs=1e-10)
    cu_first = next(rep for rep in reports if rep.region == "Cu2p" and rep.source == first[0].meta["source_path"])
    cu_second = next(rep for rep in reports if rep.region == "Cu2p" and rep.source == second[0].meta["source_path"])
    assert cu_first.be_measured == pytest.approx(932.6)
    assert cu_second.be_measured == pytest.approx(932.6)
    oxide_first = next(a for a in cu_first.assignments if a.state == "Cu2O")
    oxide_second = next(a for a in cu_second.assignments if a.state == "Cu2O")
    assert oxide_first.alpha_measured == pytest.approx(1849.2)
    assert not oxide_first.veto
    assert oxide_second.alpha_measured is None
    assert not oxide_second.veto
    assert any("元素 O" in reason for reason in oxide_second.evidence_gaps)
    assert all(a.z_alpha is None and a.z_auger is None for a in cu_second.assignments)
    for region, original in zip(regions, originals):
        np.testing.assert_array_equal(region.be, original)


@pytest.mark.parametrize("manual", [0.0, 0.3, -1.7])
def test_explicit_sample_manual_shift_overrides_auto_including_zero(tmp_path, manual):
    first, second = _two_samples(tmp_path)
    regions = first + second
    shifts = {sample_key(first[0]): manual}
    for region in first:
        assert effective_shift(region, regions, shifts) == manual
    assert effective_shift(second[1], regions, shifts) == pytest.approx(-2.0)
    reports = identify_all(regions, TextbookKB.load(), manual_shifts=shifts)
    first_reports = [rep for rep in reports if rep.source == first[0].meta["source_path"]]
    assert all(rep.shift_applied == manual for rep in first_reports)
    carbon = next(rep for rep in first_reports if rep.region == "C1s")
    assert carbon.be_measured == pytest.approx(285.8 + manual)
    assert effective_shift(first[0], regions, {}) == pytest.approx(-1.0)


def test_group_without_carbon_stays_uncalibrated_and_empty_input_is_valid(tmp_path):
    carbon = bind_source(_peak("C1s", 286.8), tmp_path / "carbon.csv")
    copper = bind_source(_peak("Cu2p", 932.6), tmp_path / "copper.csv")
    assert effective_shift(copper, [carbon, copper]) == 0.0
    reports = identify_all([carbon, copper], TextbookKB.load())
    assert reports[1].shift_applied == 0.0
    assert identify_all([], TextbookKB.load()) == []


def test_cross_element_confirmation_never_borrows_foreign_oxygen(tmp_path):
    first = bind_source(_peak("Li1s", 55.6), tmp_path / "first.vms")
    oxygen = bind_source(_peak("O1s", 528.5), tmp_path / "first.vms")
    second = bind_source(_peak("Li1s", 55.6), tmp_path / "second.vms")
    reports = identify_all([first, oxygen, second], TextbookKB.load())
    own = next(a for a in reports[0].assignments if a.state == "Li_2O")
    foreign = next(a for a in reports[2].assignments if a.state == "Li_2O")
    assert not own.veto
    assert any(status == "通过" for _, status in own.cross)
    assert not foreign.veto and foreign.evidence_gaps
    assert all(status == "无对应谱" for _, status in foreign.cross)


def test_generic_directory_binds_each_files_real_source(tmp_path):
    first = tmp_path / "C1s.csv"
    second = tmp_path / "Cu2p.csv"
    first.write_text("283,10\n284,50\n285,10\n", encoding="utf-8")
    second.write_text("931,10\n932,50\n933,10\n", encoding="utf-8")
    regions = sniff_and_import(tmp_path)
    assert len(regions) == 2
    assert {region.meta["source_path"] for region in regions} == {str(first), str(second)}
    assert len({sample_key(region) for region in regions}) == 2


def test_source_free_loader_still_binds_per_file_inside_directory(tmp_path, monkeypatch):
    from autoxps.core import importers

    paths = [tmp_path / "one.xlsx", tmp_path / "two.xlsx"]
    for path in paths:
        path.touch()
    monkeypatch.setitem(importers._EXT_LOADERS, ".xlsx", lambda path: [_peak("Cu2p", 932.6)])
    regions = sniff_and_import(tmp_path)
    assert {region.meta["source_path"] for region in regions} == {str(path) for path in paths}
    assert len({sample_key(region) for region in regions}) == 2


def test_vgd_directory_binding_uses_actual_spectrum_paths():
    directory = Path(__file__).parent / "data" / "thermo"
    regions = sniff_and_import(directory)
    assert regions
    for region in regions:
        assert Path(region.meta["source_path"]).suffix.lower() == ".vgd"
        assert region.meta["source_path"] == str(Path(region.meta["source"]).resolve())
        assert region.meta["import_source"] == str(directory.resolve())
    assert all(region.meta["sample_id"] == sample_key(region) for region in regions)


def test_unprefixed_thermo_label_without_position(tmp_path):
    region = bind_source(_peak("Cu2p", 932.6), tmp_path / "measurement" / "Cu2p.VGD")
    assert sample_label(region) == "measurement"
