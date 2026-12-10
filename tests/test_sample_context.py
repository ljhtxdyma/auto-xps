"""样本身份、真实来源及样本级荷电/辅助谱隔离回归。"""
from operator import getitem
from pathlib import Path

import numpy as np
import pytest

from autoxps.core.context import bind_source, effective_shift, sample_key, sample_label
from autoxps.core.importers import sniff_and_import
from autoxps.core.model import XPSRegion
from autoxps.identify.engine import identify_all
from autoxps.knowledge.textbook import TextbookKB

from contracts import call


def _peak(name, center, **meta):
    be = np.linspace(center - 5, center + 5, 201)
    return XPSRegion(
        name=name, be=be, counts=1000 * np.exp(-((be - center) / 0.5) ** 2) + 10,
        meta=meta,
    )


def _two_samples(tmp_path):
    first_path, second_path = tmp_path / "a.json", tmp_path / "b.json"
    first = [call(bind_source, call(_peak, name, center), first_path) for name, center in [
        ("C1s", 285.8), ("Cu2p", 933.6), ("CuLM2", 571.0), ("O1s", 531.5),
    ]]
    second = [call(bind_source, call(_peak, name, center), second_path) for name, center in [
        ("C1s", 286.8), ("Cu2p", 934.6),
    ]]
    return first, second


def test_unassigned_identity_and_explicit_sample_id_priority():
    bare = call(_peak, "Cu2p", 932.6)
    assert call(sample_key, bare) == "_unassigned"
    assert call(sample_label, bare) == "未分组样本"
    bare.name = "P4·Cu2p"
    assert call(sample_key, bare) == "_unassigned"
    assert call(sample_key, call(_peak, "Cu2p", 932.6, hv=1486.6)) == "_unassigned"
    bare.meta.update(sample_id="user-assigned", source="other.vms", group="elsewhere")
    assert call(sample_key, bare) == "user-assigned"


def test_bind_preserves_actual_vgd_source_and_position_groups(tmp_path):
    project = tmp_path / "Experiment.vgx"
    source = tmp_path / "4" / "Group" / "Cu2p Scan.VGD"
    cu = call(_peak, "P4·Cu2p", 932.6, source=str(source), origin="Thermo VGD")
    assert call(bind_source, cu, project) is cu
    assert cu.meta["source"] == str(source)
    assert cu.meta["source_path"] == str(source.resolve())
    assert cu.meta["import_source"] == str(project.resolve())
    old_key = call(sample_key, cu)
    call(bind_source, cu, tmp_path)
    assert call(sample_key, cu) == old_key
    assert cu.meta["source_path"] == str(source.resolve())
    same = call(bind_source, call(_peak, "C1s", 285.8, source=str(source.with_name("C1s Scan.VGD"))), project)
    other = call(bind_source, call(_peak, "P5·Cu2p", 932.6, source=str(tmp_path / "5" / "Group" / source.name)), project)
    assert call(sample_key, cu) == call(sample_key, same)
    assert call(sample_key, cu) != call(sample_key, other)
    assert call(sample_label, same) == "Experiment · P4"
    assert "P4" in call(sample_label, cu) and "P5" in call(sample_label, other)


@pytest.mark.parametrize("suffix", [".json", ".xlsx", ".xlsm"])
def test_multiregion_json_and_workbooks_group_by_file(tmp_path, suffix):
    path = tmp_path / ("sample" + suffix)
    carbon = call(bind_source, call(_peak, "P1·C1s", 284.8, group="first"), path)
    copper = call(bind_source, call(_peak, "P2·Cu2p", 932.6, group="second"), path)
    assert call(sample_key, carbon) == call(sample_key, copper)
    assert call(sample_label, carbon) == "sample"


def test_vamas_group_and_generic_independent_files_are_not_conflated(tmp_path):
    path = tmp_path / "sample.vms"
    first = call(bind_source, call(_peak, "C1s", 284.8, origin="VAMAS", group="spot-a"), path)
    paired = call(bind_source, call(_peak, "Cu2p", 932.6, origin="VAMAS", group="spot-a"), path)
    second = call(bind_source, call(_peak, "Cu2p", 932.6, origin="VAMAS", group="spot-b"), path)
    assert call(sample_key, first) == call(sample_key, paired)
    assert call(sample_key, first) != call(sample_key, second)
    assert call(sample_label, first) == "sample · spot-a"
    carbon_file = call(bind_source, call(_peak, "C1s", 284.8), tmp_path / "C1s.csv")
    copper_file = call(bind_source, call(_peak, "Cu2p", 932.6), tmp_path / "Cu2p.csv")
    assert call(sample_key, carbon_file) != call(sample_key, copper_file)
    assert "source" not in carbon_file.meta
    assert call(sample_label, carbon_file) == "C1s"


def test_position_and_group_tags_are_distinct_without_explicit_ids(tmp_path):
    source = str(tmp_path / "combined.txt")
    first = call(_peak, "P4·C1s", 284.8, source=source)
    paired = call(_peak, "P4·Cu2p", 932.6, source=source)
    other = call(_peak, "P5·Cu2p", 932.6, source=source)
    assert call(sample_key, first) == call(sample_key, paired)
    assert call(sample_key, first) != call(sample_key, other)
    other.meta["position"] = "P4"
    assert call(sample_key, first) == call(sample_key, other)
    assert call(sample_label, first) == "combined · P4"
    grouped = call(_peak, "Cu2p", 932.6, group="group without source")
    assert call(sample_key, grouped) != "_unassigned"


def test_bind_source_preserves_explicit_identity_and_preferred_source_path(tmp_path):
    actual = tmp_path / "actual.csv"
    region = call(_peak, "Cu2p", 932.6, source="legacy.csv", source_path=str(actual), sample_id="named")
    call(bind_source, region, tmp_path / "session-directory")
    assert region.meta["source"] == "legacy.csv"
    assert region.meta["source_path"] == str(actual)
    assert call(sample_key, region) == "named"


def test_identify_all_uses_only_own_samples_carbon_auger_and_elements(tmp_path):
    first, second = _two_samples(tmp_path)
    regions = [first[0], second[0], second[1], first[2], first[3], first[1]]
    originals = [region.be.copy() for region in regions]
    reports = call(identify_all, regions, call(TextbookKB.load))
    assert [(rep.region, rep.source) for rep in reports] == [
        (region.name, region.meta["source_path"]) for region in regions if region.name != "CuLM2"
    ]
    for report in reports:
        expected = -1.0 if report.source == first[0].meta["source_path"] else -2.0
        assert report.shift_applied == pytest.approx(expected, abs=1e-10)
    cu_first = call(next, (rep for rep in reports if rep.region == "Cu2p" and rep.source == first[0].meta["source_path"]))
    cu_second = call(next, (rep for rep in reports if rep.region == "Cu2p" and rep.source == second[0].meta["source_path"]))
    assert cu_first.be_measured == pytest.approx(932.6)
    assert cu_second.be_measured == pytest.approx(932.6)
    oxide_first = call(next, (a for a in cu_first.assignments if a.state == "Cu2O"))
    oxide_second = call(next, (a for a in cu_second.assignments if a.state == "Cu2O"))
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
    shifts = {call(sample_key, first[0]): manual}
    for region in first:
        assert call(effective_shift, region, regions, shifts) == manual
    assert call(effective_shift, second[1], regions, shifts) == pytest.approx(-2.0)
    reports = call(identify_all, regions, call(TextbookKB.load), manual_shifts=shifts)
    first_reports = [rep for rep in reports if rep.source == first[0].meta["source_path"]]
    assert all(rep.shift_applied == manual for rep in first_reports)
    carbon = call(next, (rep for rep in first_reports if rep.region == "C1s"))
    assert carbon.be_measured == pytest.approx(285.8 + manual)
    assert call(effective_shift, first[0], regions, {}) == pytest.approx(-1.0)


def test_group_without_carbon_stays_uncalibrated_and_empty_input_is_valid(tmp_path):
    carbon = call(bind_source, call(_peak, "C1s", 286.8), tmp_path / "carbon.csv")
    copper = call(bind_source, call(_peak, "Cu2p", 932.6), tmp_path / "copper.csv")
    assert call(effective_shift, copper, [carbon, copper]) == 0.0
    reports = call(identify_all, [carbon, copper], call(TextbookKB.load))
    assert len(reports) == 2, "两条谱都应给出归属报告"
    assert call(getattr, call(getitem, reports, 1), "shift_applied") == 0.0
    assert call(identify_all, [], call(TextbookKB.load)) == []


def test_cross_element_confirmation_never_borrows_foreign_oxygen(tmp_path):
    first = call(bind_source, call(_peak, "Li1s", 55.6), tmp_path / "first.vms")
    oxygen = call(bind_source, call(_peak, "O1s", 528.5), tmp_path / "first.vms")
    second = call(bind_source, call(_peak, "Li1s", 55.6), tmp_path / "second.vms")
    reports = call(identify_all, [first, oxygen, second], call(TextbookKB.load))
    assert len(reports) == 3, "三条谱都应给出归属报告"
    own = call(next, (a for a in call(getattr, call(getitem, reports, 0), "assignments") if a.state == "Li_2O"))
    foreign = call(next, (a for a in call(getattr, call(getitem, reports, 2), "assignments") if a.state == "Li_2O"))
    assert not own.veto
    assert any(status == "通过" for _, status in own.cross)
    assert not foreign.veto and foreign.evidence_gaps
    assert all(status == "无对应谱" for _, status in foreign.cross)


def test_generic_directory_binds_each_files_real_source(tmp_path):
    first = tmp_path / "C1s.csv"
    second = tmp_path / "Cu2p.csv"
    first.write_text("283,10\n284,50\n285,10\n", encoding="utf-8")
    second.write_text("931,10\n932,50\n933,10\n", encoding="utf-8")
    regions = call(sniff_and_import, tmp_path)
    assert len(regions) == 2
    assert {region.meta["source_path"] for region in regions} == {str(first), str(second)}
    assert len({call(sample_key, region) for region in regions}) == 2


def test_source_free_loader_still_binds_per_file_inside_directory(tmp_path, monkeypatch):
    from autoxps.core import importers

    paths = [tmp_path / "one.xlsx", tmp_path / "two.xlsx"]
    for path in paths:
        path.touch()
    monkeypatch.setitem(importers._EXT_LOADERS, ".xlsx", lambda path: [_peak("Cu2p", 932.6)])
    regions = call(sniff_and_import, tmp_path)
    assert {region.meta["source_path"] for region in regions} == {str(path) for path in paths}
    assert len({call(sample_key, region) for region in regions}) == 2
    # 名称表之外的加载器退回它的函数名：取名不影响导入，也不冒充某个登记过的解析器
    assert {region.meta.get("importer") for region in regions} == {"<lambda>"}


def test_vgd_directory_binding_uses_actual_spectrum_paths():
    directory = Path(__file__).parent / "data" / "thermo"
    regions = call(sniff_and_import, directory)
    assert regions
    for region in regions:
        assert Path(region.meta["source_path"]).suffix.lower() == ".vgd"
        assert region.meta["source_path"] == str(Path(region.meta["source"]).resolve())
        assert region.meta["import_source"] == str(directory.resolve())
    assert all(region.meta["sample_id"] == call(sample_key, region) for region in regions)


def test_unprefixed_thermo_label_without_position(tmp_path):
    region = call(bind_source, call(_peak, "Cu2p", 932.6), tmp_path / "measurement" / "Cu2p.VGD")
    assert call(sample_label, region) == "measurement"
