"""Explicit KherveFitting sample rows survive import, calibration, GUI and sessions."""
import json
from operator import getitem

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from autoxps.core.context import orbital_name, sample_key, sample_label
from autoxps.core.importers import sniff_and_import
from contracts import call, raises
from autoxps.core.model import XPSRegion
from autoxps.core.session import normalize_state, read_workspace, save_workspace
from autoxps.gui.main_window import MainWindow
from autoxps.identify.engine import identify_all
from autoxps.knowledge.textbook import TextbookKB


def spectrum(center):
    axis = np.linspace(center - 10, center + 10, 401)
    return {"B.E.": axis.tolist(), "Raw Data": (10 + 1000 * np.exp(-((axis - center) / .4) ** 2)).tolist()}


def project(tmp_path, core, names, filename="sample.json"):
    path = tmp_path / filename
    path.write_text(json.dumps({"Core levels": core, "SampleNames": names}), encoding="utf-8")
    return path


def two_samples(tmp_path, second_suffix="1"):
    core = {}
    for suffix, charge, oxygen in [("", 1., 528.5), (second_suffix, 2., 532.)]:
        for name, center in [("C1s", 284.8), ("Cu2p", 932.6), ("Li1s", 55.6), ("O1s", oxygen), ("CuLM2", 570.)]:
            core[name + suffix] = spectrum(center + charge)
    return project(tmp_path, core, {"0": "相同显示名", "1": "相同显示名"})


@pytest.mark.parametrize("second_suffix", ["1", ".1"])
def test_two_rows_use_their_own_carbon_auger_and_explicit_cross_check(tmp_path, second_suffix):
    path = two_samples(tmp_path, second_suffix)
    regions = call(sniff_and_import, path)
    reports = call(identify_all, regions, call(TextbookKB.load))
    assert len({call(sample_key, r) for r in regions}) == 2
    assert len({call(sample_label, r) for r in regions}) == 2
    assert [r.name for r in regions] == list(json.loads(path.read_text())['Core levels'])
    report_by_name = {r.region: r for r in reports}
    for name, shift in [("", -1.), (second_suffix, -2.)]:
        copper = call(getitem, report_by_name, "Cu2p" + name)
        assert copper.shift_applied == pytest.approx(shift)
        assert copper.be_measured == pytest.approx(932.6)
        oxide = call(next, (a for a in copper.assignments if a.state == "Cu2O"))
        assert oxide.alpha_measured == pytest.approx(1849.2)
        lithium = call(getitem, report_by_name, "Li1s" + name)
        li_oxide = call(next, (a for a in lithium.assignments if a.state == "Li_2O"))
        assert li_oxide.veto is bool(name)
        assert [status for _, status in li_oxide.cross] == ["缺失" if name else "通过"]
    assert all("LM" not in r.region for r in reports)


@pytest.mark.parametrize("name", ["unknown", "Cu2p3", "Fe2p3", "C1s2", "C1s1_2"])
def test_ambiguous_or_unresolved_regions_are_isolated_and_explained(tmp_path, name):
    path = project(tmp_path, {"C1s": spectrum(284.8), name: spectrum(932.6)}, {"0": "a", "1": "b", "3": "c"})
    packed = call(sniff_and_import, path)
    first, second = call(getitem, packed, 0), call(getitem, packed, 1)
    assert call(sample_key, first) != call(sample_key, second)
    assert "分组待确认" in call(sample_label, second)
    assert "按区域隔离" in second.meta["identity_warning"]
    assert "canonical_orbital" not in second.meta


@pytest.mark.parametrize("name", ["CuLM2", "CuLM3", "Co2p3/2"])
def test_natural_trailing_digits_are_kept_as_row_zero(tmp_path, name):
    path = project(tmp_path, {"C1s": spectrum(284.8), name: spectrum(780.)}, {"0": "a", "1": "b"})
    packed = call(sniff_and_import, path)
    first, second = call(getitem, packed, 0), call(getitem, packed, 1)
    assert call(sample_key, first) == call(sample_key, second)
    assert call(orbital_name, second) == name == second.name


@pytest.mark.parametrize("names", [{}, {"Cu2p1": "legacy"}, []])
def test_legacy_mapping_preserves_names_and_file_grouping(tmp_path, names):
    path = project(tmp_path, {"C1s1": spectrum(284.8), "Cu2p1": spectrum(932.6)}, names)
    regions = call(sniff_and_import, path)
    assert len({call(sample_key, r) for r in regions}) == 1
    assert [call(orbital_name, r) for r in regions] == ["C1s1", "Cu2p1"]
    assert all("canonical_orbital" not in r.meta for r in regions)


@pytest.mark.parametrize("names", [{"01": "a", "1": "b"}, {"0": None}, {"-1": "a"}, {"+1": "a"}])
def test_invalid_numeric_row_metadata_is_rejected_without_merging(tmp_path, names):
    path = project(tmp_path, {"C1s": spectrum(284.8)}, names)
    raises(ValueError, sniff_and_import, path, match="SampleNames")


def test_explicit_row_zero_suffix_and_different_source_are_distinct(tmp_path):
    core = {"C1s0": spectrum(284.8), "Cu2p0": spectrum(932.6)}
    first = call(sniff_and_import, project(tmp_path, core, {"0": "same"}))
    second = call(sniff_and_import, project(tmp_path, core, {"0": "same"}, "other.json"))
    assert call(sample_key, first[0]) == call(sample_key, first[1])
    assert call(sample_key, first[0]) != call(sample_key, second[0])


def test_new_and_old_session_keys_are_not_reinferred(tmp_path):
    regions = call(sniff_and_import, two_samples(tmp_path))
    state = call(normalize_state, {}, regions)
    state["calibrations"] = {call(sample_key, regions[0]): .75}
    path = call(save_workspace, tmp_path / "new.axp.json", regions, {}, [], state)
    loaded = call(read_workspace, path)
    assert loaded["state"] == state
    assert [r.meta for r in loaded["regions"]] == [r.meta for r in regions]
    old = call(XPSRegion, "C1s1", [280., 285., 290.], [10., 50., 10.],
                    {"source": "old.json", "sample_id": "historical-sample", "canonical_orbital": "C1s"})
    old_state = call(normalize_state, {}, [old])
    old_state["calibrations"] = {"historical-sample": -2.}
    old_path = call(save_workspace, tmp_path / "old.axp.json", [old], {}, [], old_state)
    restored = call(read_workspace, old_path)
    assert call(sample_key, restored["regions"][0]) == "historical-sample"
    assert restored["state"]["calibrations"] == {"historical-sample": -2.}
    assert call(orbital_name, call(XPSRegion, "C1s1", [280., 285., 290.], [10., 50., 10.])) == "C1s1"


@pytest.mark.parametrize("canonical,expected", [
    ("C1s", "C1s"), (None, "C 1s (1)"), ("", "C 1s (1)"),
    (7, "C 1s (1)"), (["C1s"], "C 1s (1)"), (True, "C 1s (1)"),
])
def test_canonical_orbital_is_used_only_as_a_non_empty_string(canonical, expected):
    """规范轨道只认非空字符串：其他类型的元数据不替代显示用的原名。"""
    region = call(XPSRegion, "C 1s (1)", [280., 285., 290.], [10., 50., 10.], {"canonical_orbital": canonical})
    assert call(orbital_name, region) == expected


def test_gui_shows_unresolved_sample_warning_and_original_names(tmp_path):
    app = QApplication.instance() or QApplication([])
    win = call(MainWindow)
    path = project(tmp_path, {"C1s": spectrum(284.8), "unknown": spectrum(532.)}, {"0": "a", "1": "b"})
    try:
        call(win.load_file, path)
        assert len(win._regions) == 2, "两条谱都应进入工作区"
        second = win._regions[1]
        assert second.name == "unknown"
        assert "分组待确认" in call(sample_label, second)
        item = win._navigation._items[1]
        assert "无法确认样本分组" in item.toolTip(0)
        assert "分组待确认" in item.parent().text(0)
    finally:
        win.close()
        app.processEvents()
