"""Missing measurements retain candidates; adequate explicit checks can contradict them."""
import json

from operator import getitem

import numpy as np
import pytest
from openpyxl import load_workbook
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from autoxps.core.context import bind_source
from autoxps.core.model import XPSRegion
from autoxps.core.session import read_workspace, save_workspace
from autoxps.gui.main_window import MainWindow
from autoxps.gui.workspace import _restore_identification, restore_workspace, snapshot_state
from autoxps.identify.engine import Assignment, RegionReport, identify_region
from autoxps.knowledge.textbook import TextbookKB
from autoxps.report.xlsx import export_integrated_report
from contracts import call
from table_views import cell


@pytest.fixture(scope="module")
def kb():
    return call(TextbookKB.load)


def peak(name, center, lo=None, hi=None, n=401, flat=False):
    axis = np.linspace(center - 10 if lo is None else lo, center + 10 if hi is None else hi, n)
    counts = np.full(n, 10.) if flat else 10 + 1000 * np.exp(-((axis - center) / .4) ** 2)
    return call(XPSRegion, name, axis, counts)


def candidate(region, kb, regions, state, shift=0.):
    report = call(identify_region, region, kb, regions, shift)
    assert report is not None, f"{region.name} 应给出归属报告"
    hits = [a for a in report.assignments if a.state == state]
    assert hits, f"归属表应包含 {state}"
    return hits[0]


@pytest.mark.parametrize("aux", [None, "flat", "wrong_energy", "auger", "unrelated_name"])
def test_missing_usable_element_peak_retains_oxide(kb, aux):
    copper = peak("Cu2p", 932.43)
    spectra = [copper]
    options = {
        "flat": peak("O1s", 531., flat=True),
        "wrong_energy": peak("O1s", 100.),
        "auger": peak("OKLL", 531.),
        "unrelated_name": peak("Other", 531.),
    }
    if aux is not None:
        spectra.append(options[aux])
    oxide = candidate(copper, kb, spectra, "Cu2O")
    assert not oxide.veto and oxide.z_total < 1
    assert oxide.verdict.startswith("证据不足")
    assert oxide.evidence_gaps == ["元素 O 无可用窄扫峰"]
    assert oxide.z_auger is None and oxide.z_alpha is None


@pytest.mark.parametrize("name", ["Cu2p", "Cu2p_test", "Cu2p3/2"])
def test_usable_oxygen_clears_formula_gap_without_requiring_auger(kb, name):
    copper, oxygen = peak(name, 932.43), peak("O1s", 530.5)
    oxide = candidate(copper, kb, [copper, oxygen], "Cu2O")
    assert not oxide.veto and not oxide.evidence_gaps
    assert oxide.verdict == "高可信"


def test_unknown_orbital_never_uses_first_reference_table_as_positive(kb):
    from autoxps.identify.engine import _presence

    unknown = peak("Cu9z", 932.6)
    assert "Cu" not in call(_presence, [unknown], kb, 0.)


@pytest.mark.parametrize("kind", ["missing", "wrong_window", "partial", "short", "sparse"])
def test_unmeasured_cross_check_is_gap_not_veto(kb, kind):
    lithium = peak("Li1s", 55.6)
    windows = {
        "wrong_window": peak("O1s", 540., 536., 544.),
        "partial": peak("O1s", 532., 528., 535.),
        "short": peak("O1s", 532., 520., 540., n=4),
        "sparse": peak("O1s", 532., 520., 540., n=21),
    }
    regions = [lithium] + ([] if kind == "missing" else [windows[kind]])
    oxide = candidate(lithium, kb, regions, "Li_2O")
    assert not oxide.veto and oxide.evidence_gaps
    assert all(status != "缺失" for _, status in oxide.cross)


@pytest.mark.parametrize("flat", [False, True])
def test_adequate_explicit_cross_check_still_vetoes(kb, flat):
    lithium = peak("Li1s", 55.6)
    oxygen = peak("O1s", 532., 520., 540., flat=flat)
    oxide = candidate(lithium, kb, [lithium, oxygen], "Li_2O")
    assert oxide.veto and oxide.verdict.startswith("否决(")
    assert oxide.veto_reasons == ["伴峰缺失 O1s@528.5"]


def test_positive_peak_in_partial_window_passes(kb):
    lithium = peak("Li1s", 55.6)
    oxygen = peak("O1s", 528.5, 528., 530., n=201)
    oxide = candidate(lithium, kb, [lithium, oxygen], "Li_2O")
    assert not oxide.veto
    assert [status for _, status in oxide.cross] == ["通过"]


@pytest.mark.parametrize("local_points,veto", [(4, False), (5, True)])
def test_absence_needs_five_samples_inside_check_band(kb, local_points, veto):
    lithium = peak("Li1s", 55.6)
    axis = np.concatenate(([526.], np.linspace(527.1, 529.9, local_points), [531.]))
    oxygen = call(XPSRegion, "O1s", axis, np.full(len(axis), 10.))
    oxide = candidate(lithium, kb, [lithium, oxygen], "Li_2O")
    assert oxide.veto is veto


@pytest.mark.parametrize("reverse", [False, True])
def test_all_same_orbital_windows_are_searched(kb, reverse):
    lithium = peak("Li1s", 55.6)
    windows = [peak("O1s", 532., 520., 540.), peak("O1s", 528.5, 520., 540.)]
    if reverse:
        windows.reverse()
    oxide = candidate(lithium, kb, [lithium, *windows], "Li_2O")
    assert not oxide.veto
    assert [status for _, status in oxide.cross] == ["通过"]


@pytest.mark.parametrize("shift", [-2., 2.])
def test_cross_check_coverage_and_peaks_use_calibrated_axis(kb, shift):
    lithium = peak("Li1s", 55.6 - shift)
    oxygen = peak("O1s", 532. - shift, 526.8 - shift, 530.2 - shift, flat=True)
    oxide = candidate(lithium, kb, [lithium, oxygen], "Li_2O", shift)
    assert oxide.veto
    matched = peak("O1s", 528.5 - shift, 526.8 - shift, 530.2 - shift)
    assert not candidate(lithium, kb, [lithium, matched], "Li_2O", shift).veto


def test_direct_identification_never_borrows_foreign_auxiliary(kb, tmp_path):
    lithium = call(bind_source, peak("Li1s", 55.6), tmp_path / "own.vms")
    foreign = call(bind_source, peak("O1s", 528.5), tmp_path / "other.vms")
    oxide = candidate(lithium, kb, [lithium, foreign], "Li_2O")
    assert not oxide.veto and "元素 O 无可用窄扫峰" in oxide.evidence_gaps
    assert [status for _, status in oxide.cross] == ["无对应谱"]


@pytest.mark.parametrize("z,prefix", [(0.1, "证据不足"), (1.5, "证据不足"), (2.5, "存疑；证据不足"), (5., "不符；证据不足")])
def test_missing_evidence_does_not_hide_measured_disagreement(z, prefix):
    assignment = call(Assignment, "X", 100., z, evidence_gaps=["O1s 无对应谱"])
    assert call(getattr, assignment, "verdict").startswith(prefix)
    assignment.veto_reasons.append("伴峰缺失")
    assert call(getattr, assignment, "verdict") == "否决(伴峰缺失)"


def test_best_and_z_order_do_not_reward_completeness(kb):
    copper = peak("Cu2p", 932.43)
    report = call(identify_region, copper, kb, [copper])
    assert report is not None, "Cu2p 应给出归属报告"
    oxide = candidate(copper, kb, [copper], "Cu2O")
    metal = candidate(copper, kb, [copper], "Cu(0)")
    assert oxide.z_total < metal.z_total

    def position(assignment):
        assert assignment in report.assignments, "归属表应包含该候选"
        return report.assignments.index(assignment)

    assert position(oxide) < position(metal)
    complete = call(Assignment, "complete", 100., .3)
    incomplete = call(Assignment, "incomplete", 100., .1, evidence_gaps=["O1s"])
    vetoed = call(Assignment, "contradicted", 100., 0., veto_reasons=["伴峰缺失"])
    report = call(RegionReport, "T", "T", "T1s", 100., 0., [complete, incomplete, vetoed])
    assert call(getattr, report, "best") is incomplete


def test_full_verdict_survives_gui_session_and_excel(kb, tmp_path):
    app = QApplication.instance() or QApplication([])
    win = call(MainWindow)
    copper = peak("Cu2p", 932.43)
    source = tmp_path / "sample.json"
    source.write_text(json.dumps({"Core levels": {
        "Cu2p": {"B.E.": copper.be.tolist(), "Raw Data": copper.counts.tolist()},
    }}), encoding="utf-8")
    try:
        call(win.load_file, source)
        assert len(win._regions) == 1, "导入应生成一条谱"
        call(win._on_textbook_clicked)
        assert win._identify is not None, "化学态归属入口应生成归属表"
        rows = call(win._identify_rows)
        assert len(rows) == 1 and len(rows[0]) == 6
        verdict = rows[0][5]
        assert "证据不足" in verdict and "元素" in verdict
        item = cell(win._identify, 0, 5)
        assert item.data(Qt.UserRole) == item.toolTip() == verdict
        assert "需补测" not in item.text()
        assert "[其他候选]" in win._log.toPlainText()
        path = call(save_workspace, tmp_path / "new.axp.json", win._regions, {}, [], call(snapshot_state, win))
        call(restore_workspace, win, call(read_workspace, path))
        assert call(win._identify_rows) == rows
        workbook = call(export_integrated_report, tmp_path / "evidence.xlsx", [], rows)
        book = load_workbook(workbook)
        try:
            sheet = book["元素归属"]
            assert sheet.max_column == 6 and sheet["F2"].value == verdict
            assert sheet["F2"].alignment.wrap_text
        finally:
            book.close()
        old_rows = [rows[0][:5] + ("否决(缺元素 O)",)]
        call(_restore_identification, win, old_rows)
        old_path = call(save_workspace, tmp_path / "old.axp.json", win._regions, {}, [], call(snapshot_state, win))
        call(restore_workspace, win, call(read_workspace, old_path))
        assert call(win._identify_rows) == old_rows
        assert cell(win._identify, 0, 5).text() == "否决(缺元素 O)"
        call(win._on_textbook_clicked)
        assert call(getitem, call(getitem, call(win._identify_rows), 0), 5) == verdict
    finally:
        win.close()
        app.processEvents()
