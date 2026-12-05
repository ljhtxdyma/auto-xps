"""完整现场恢复、追加导入和样本校准的用户流程回归。"""
import json
from types import SimpleNamespace

from operator import getitem

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QListWidget

from autoxps.core.context import sample_key, sample_label
from autoxps.fit.refine import RefineResult
from autoxps.gui.main_window import MainWindow
from autoxps.gui.workspace import restore_workspace, snapshot_state
from contracts import call, raises, require
from table_views import current_table


@pytest.fixture
def workspace(tmp_path):
    app = QApplication.instance() or QApplication([])
    win = call(MainWindow)
    for name in ("sample-A", "sample-B", "unanalysed"):
        folder = tmp_path / name
        folder.mkdir()
        np.savetxt(folder / "Co2p.csv", [[770, 10], [771, 40], [772, 20]], delimiter=",")
        call(win.load_file, folder / "Co2p.csv")
    # 夹具随后的步骤依赖导入结果；契约失败时由 conftest 在调用阶段以断言报出。
    for index in (0, 1) if require(len(win._regions) == 3, "夹具导入的三条谱应全部进入工作区") else ():
        win._tabs.setCurrentIndex(index)
        region = win._current_region
        require(region is not None, f"夹具切到第 {index + 1} 页后应有当前区域")
        fractions = np.array([.2, .8]) if index == 0 else np.array([.7, .3])
        fitted = call(RefineResult, ["Co metal", "CoO"], fractions, .2, .1, .99,
                             region.counts/40, region.be.copy(),
                             [("Co metal", np.zeros(3)), ("CoO", region.counts/40)], 40.)
        call(win._on_analysis_done, {"phases": fitted.phases, "fractions": fractions,
                               "std": np.array([.03, .04]), "refined": fitted if index == 0 else None})
        win._manual_shift = [-1.2, 2.3][index]
    yield win
    win.close()
    app.processEvents()


def test_snapshot_restores_without_sources_and_does_not_append(workspace, tmp_path, monkeypatch):
    win = workspace
    call(win._toggle_view, "raw", False)
    call(win._toggle_view, "normalize", True)
    win.canvas._plot.setRange(xRange=[770, 775], yRange=[-.3, 1.2], padding=0)
    before = call(snapshot_state, win)
    path = tmp_path / "完整现场.axp.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
    call(win._on_save_session)
    assert path.exists(), win.statusBar().currentMessage()
    for source in win._session_sources:
        from pathlib import Path
        Path(source).unlink()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    original_ids = [id(region) for region in win._regions]
    call(win._on_open_session)
    assert len(win._regions) == 3 and len(win._analyses) == 2
    assert [id(region) for region in win._regions] != original_ids
    assert win._tabs.currentIndex() == 1
    assert win._manual_shift == 2.3
    raw_item = win.canvas._raw_item
    require(raw_item is not None, "恢复现场后原始谱曲线应已建立")  # 为 None 时测试代码会在 isVisible 上报错
    assert not raw_item.isVisible()
    np.testing.assert_allclose(win.canvas._plot.viewRange(), before["view_range"])
    assert win._view_flags == before["view_flags"]
    assert win._vbar.actions()[0].isChecked() is False
    win._tabs.setCurrentIndex(0)
    assert win._manual_shift == -1.2
    assert win._last_analysis["refined"].normalization_peak == 40.
    win._tabs.setCurrentIndex(2)
    assert win._last_analysis is None and current_table(win).rowCount() == 0
    call(win._on_open_session)
    assert len(win._regions) == 3 and len(win._region_tables) == 3


def test_snapshot_restores_overlay_identification_and_log(workspace, tmp_path):
    from autoxps.core.session import read_workspace, save_workspace
    from autoxps.gui.workspace import _restore_identification

    win = workspace
    call(_restore_identification, win, [["A · Co2p", "Co", "780", "CoO", "0.4", "可信"]])
    win.canvas.show_overlay(win._regions[:2])
    call(win._render_current)
    win._tabs.setCurrentIndex(win._tabs.count()-1)  # log选中时图仍为当前区域的叠加
    state = call(snapshot_state, win)
    file = call(save_workspace, tmp_path / "state.json", win._regions, win._analyses, [], state)
    call(restore_workspace, win, call(read_workspace, file))
    assert win._tabs.tabText(win._tabs.currentIndex()) == "日志"
    assert call(getitem, call(getitem, call(win._identify_rows), 0), 0) == "A · Co2p"
    assert len(win.canvas._overlay_items) == 2
    for index, item in enumerate(win.canvas._overlay_items):
        np.testing.assert_allclose(item.xData, win._regions[index].be + [-1.2, 2.3][index])
    assert win._current_region is win._regions[1]


@pytest.mark.parametrize("bad", ["missing", "malformed", "unknown_version"])
def test_failed_restore_preserves_complete_workspace(workspace, tmp_path, monkeypatch, bad):
    win = workspace
    target = tmp_path / "bad.json"
    if bad != "missing":
        target.write_text("{broken" if bad == "malformed" else json.dumps({"format":"autoxps-session", "version":999}), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(target), ""))
    region, result = win._current_region, win._last_analysis
    call(win._on_open_session)
    assert win._current_region is region and win._last_analysis is result
    assert len(win._regions) == 3 and len(win._analyses) == 2
    assert win._manual_shift == 2.3


def test_failed_import_does_not_register_source_or_drop_results(workspace, tmp_path):
    win = workspace
    sources = list(win._session_sources)
    win.load_file(tmp_path / "unreadable.vms")
    assert win._session_sources == sources and len(win._analyses) == 2


def test_calibration_rejects_nan_and_blank_restores_auto(workspace, monkeypatch):
    win = workspace
    for value in ("nan", "inf", "-inf"):
        monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: (value, True))
        call(win._on_charge_shift_clicked)
        assert win._manual_shift == 2.3
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("", True))
    call(win._on_charge_shift_clicked)
    assert call(sample_key, win._current_region) not in win._calibrations
    assert call(win._shift_for, win._current_region) == 0.


def test_legacy_missing_and_unreadable_sources_are_counted(workspace, tmp_path, monkeypatch):
    from autoxps.core.session import save_session

    win = workspace
    broken = tmp_path / "broken.csv"
    broken.write_text("not a spectrum", encoding="utf-8")
    target = call(save_session, tmp_path / "legacy.json", [str(broken), str(tmp_path / "missing.csv")])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(target), ""))
    call(win._on_open_session)
    assert len(win._regions) == 3 and "原工作现场已保留" in win.statusBar().currentMessage()


def test_save_error_and_empty_import_leave_state_intact(workspace, tmp_path, monkeypatch):
    from autoxps.core import session
    from autoxps.gui import main_window

    win = workspace
    def fail(*args, **kwargs):
        raise OSError("磁盘不可写")
    monkeypatch.setattr(session, "save_workspace", fail)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "save.json"), ""))
    call(win._on_save_session)
    assert "保存失败" in win.statusBar().currentMessage()
    monkeypatch.setattr(main_window, "sniff_and_import", lambda path: [])
    win.load_file(tmp_path / "empty.csv")
    assert len(win._regions) == 3 and "有效光谱" in win.statusBar().currentMessage()


def test_snapshot_without_a_current_region_records_the_first_region(workspace):
    """当前区域为空时快照记第 0 条：恢复时它必须是有效的区域下标（只有一条谱时 1 就不是）。"""
    win = workspace
    win._current_region = None
    assert call(snapshot_state, win)["current_region"] == 0


def test_empty_identify_tab_and_invalid_direct_calibration(workspace):
    from autoxps.core.session import normalize_state

    win = workspace
    state = call(normalize_state, {"current_tab": "identify", "current_region": 1}, win._regions)
    data = {"regions": list(win._regions), "analyses": dict(win._analyses), "sources": [], "state": state}
    call(restore_workspace, win, data)
    assert win._tabs.tabText(win._tabs.currentIndex()) == "元素归属"
    assert win._identify.rowCount() == 0
    raises(ValueError, setattr, win, "_manual_shift", float("nan"), match="有限")
    win._current_region = None
    win._manual_shift = 0.4
    assert win._manual_shift == 0.0


def test_bad_display_metadata_is_rejected_before_clearing(workspace, tmp_path, monkeypatch):
    from autoxps.core.model import XPSRegion
    from autoxps.core.session import normalize_state
    from autoxps.core import session

    win = workspace
    bad = call(XPSRegion, "new", [770, 771], [1, 2],
                    {"source_path": "E:/sample/Fe2p.vgd", "import_source": 123, "sample_id": "new-id"})
    payload = {"legacy": False, "regions": [bad], "analyses": {}, "sources": [],
               "state": call(normalize_state, {}, [bad])}
    previous = list(win._regions)
    monkeypatch.setattr(session, "read_workspace", lambda path: payload)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(tmp_path / "bad.json"), ""))
    call(win._on_open_session)
    assert all(a is b for a, b in zip(previous, win._regions))
    assert len(win._regions) == 3 and len(win._analyses) == 2
    assert "提示" in win.statusBar().currentMessage()


def test_accepting_manual_zero_keeps_override(workspace, monkeypatch):
    win = workspace
    win._manual_shift = 0.0
    def accept_default(*args, **kwargs):
        assert kwargs["text"] == "0.0"
        return kwargs["text"], True
    monkeypatch.setattr(QInputDialog, "getText", accept_default)
    call(win._on_charge_shift_clicked)
    assert call(getitem, win._calibrations, call(sample_key, win._current_region)) == 0.0
    win._current_region = None
    assert call(win._calibration_text) == ""


def test_overlay_never_adds_unselected_current_analysis(workspace, monkeypatch):
    win = workspace
    win._tabs.setCurrentIndex(0)
    result = win._last_analysis
    monkeypatch.setattr(win, "_pick_regions", lambda: [win._regions[1]])
    call(win._on_overlay_clicked)
    call(win._toggle_view, "components", False)
    call(win._toggle_view, "components", True)
    call(win._toggle_view, "model", False)
    call(win._toggle_view, "model", True)
    call(win._on_analysis_done, result)  # 后台结果到达也不向叠加模式注入当前谱的模型
    assert not win.canvas._analysis_items
    assert len(win.canvas._overlay_items) == 1
    assert win.canvas._summary_label.isHidden()


def test_source_heading_names_the_calibration_mode_and_tooltips_the_source(workspace):
    win = workspace
    for index, mode in ((0, "手动"), (2, "自动 C1s / 无校准时保留原轴")):
        win._tabs.setCurrentIndex(index)
        region = win._current_region
        require(region is not None, "区域页应有当前区域")
        shift = call(win._shift_for, region)
        assert win._source_heading.text() == f"{region.n_points:,} 个采样点  ·  能量校准 {shift:+.2f} eV（{mode}）"
        source = region.meta.get("source_path")
        require(source, "夹具导入的谱应带来源路径")
        assert win._source_heading.toolTip() == str(source)  # 完整路径只在提示里，标题保持简短
    region.meta.pop("source", None)  # 旧字段不在的谱（内存里建的、部分导入器写出的）只能靠来源路径
    call(win._update_region_heading)
    assert win._source_heading.toolTip() == str(source)


def test_navigation_tree_follows_the_region_shown_in_the_tabs(workspace):
    win = workspace
    for index in (2, 0, 1):
        win._tabs.setCurrentIndex(index)
        assert call(win._navigation._selected_region) is win._regions[index]


def test_session_dialogs_open_in_the_last_used_directory(workspace, tmp_path, monkeypatch):
    from autoxps.gui import main_window as main_window_module

    win = workspace
    directories = {}

    def save_dialog(parent, title, directory, *rest):
        directories["save"] = directory
        return "", ""

    def open_dialog(parent, title, directory, *rest):
        directories["open"] = directory
        return "", ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", save_dialog)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", open_dialog)
    call(win._on_save_session)
    call(win._on_open_session)
    assert directories == {"save": "", "open": ""}  # 还没有打开过任何文件：不预设目录
    first = tmp_path / "sample-A" / "Co2p.csv"
    call(main_window_module._remember_dir, first)
    call(win._on_save_session)
    call(win._on_open_session)
    assert directories == {"save": str(first.parent), "open": str(first.parent)}  # 上次打开的目录


@pytest.mark.parametrize("index", [1, 2])  # 1：已分析但没有精修结果；2：没有分析
def test_csv_export_without_a_refined_result_has_two_columns(workspace, tmp_path, monkeypatch, index):
    win = workspace
    win._tabs.setCurrentIndex(index)
    region = win._current_region
    require(region is not None, "区域页应有当前区域")
    target = tmp_path / f"region-{index}.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    call(win._on_export_csv)
    require(target.is_file(), "导出的 CSV 应已写入")
    lines = target.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "be_ev,counts" and len(lines) == 4
    energies = region.be + call(win._shift_for, region)
    for line, energy, counts in zip(lines[1:], energies, region.counts, strict=True):
        fields = line.split(",")
        assert len(fields) == 2
        assert float(fields[0]) == pytest.approx(float(energy))
        assert float(fields[1]) == pytest.approx(float(counts))


def test_overlay_list_items_name_their_region_and_tooltip_the_source(workspace):
    win = workspace
    widget = call(QListWidget)
    call(win._fill_overlay_list, widget)
    assert widget.count() == len(win._regions)
    for row, region in enumerate(win._regions):
        item = call(widget.item, row)
        require(item is not None, "叠加清单应列出每一条谱")
        assert item.text() == f"{call(sample_label, region)} · {region.name}"
        source = region.meta.get("source_path")
        require(source, "夹具导入的谱应带来源路径")
        assert item.toolTip() == str(source)
    win._regions[0].meta.pop("source", None)  # 旧字段不在时提示仍是来源路径，不是空串
    widget.clear()
    call(win._fill_overlay_list, widget)
    first = call(widget.item, 0)
    require(first is not None, "叠加清单应列出每一条谱")
    assert first.toolTip() == str(win._regions[0].meta["source_path"])


def test_background_result_keeps_the_log_sections_note_next_to_the_identify_tab(workspace):
    win = workspace
    call(win._identify_table)  # 归属页存在时，日志页不再是区域页之后的第一个页
    call(win._show_section, "log")
    assert win._tabs.tabText(win._tabs.currentIndex()) == "日志"
    call(win._on_analysis_done, {"phases": ["A"], "fractions": np.array([1.]), "std": np.array([.1])})
    assert win._result_note.text() == "处理记录保留导入、校准、分析和导出的执行反馈。"  # 不被分析说明冲掉
    assert [key for key, button in win._section_buttons.items() if button.isChecked()] == ["log"]


def test_identify_reports_are_logged_with_their_best_candidate_or_as_unmatched(workspace):
    win = workspace
    best = SimpleNamespace(state="C-C", z_total=0.12, verdict="高可信")
    other = SimpleNamespace(state="C-O", z_total=1.30, verdict="证据不足")
    reports = [
        SimpleNamespace(region="C1s", best=best, be_measured=284.8, assignments=[best, other]),
        SimpleNamespace(region="O1s", best=None, be_measured=531.2, assignments=[]),
        SimpleNamespace(region="Survey", best=None, be_measured=None, assignments=[]),  # 没有主峰：不记
    ]
    call(win._log_identify_reports, reports)
    logged = [line.split("] ", 1)[1] for line in win._log.toPlainText().splitlines() if "[归属]" in line or "[其他候选]" in line]
    assert logged == ["[归属] C1s: C-C（z=0.12 高可信）", "[其他候选] C1s: C-O（z=1.30 证据不足）",
                      "[归属] O1s: 主峰 531.20 eV 无匹配化学态"]


def test_manual_shift_without_a_current_region_reports_zero_applied_shift(workspace, monkeypatch):
    win = workspace
    win._current_region = None  # 没有选中的谱：输入的位移不落到任何样本上
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("1.5", True))
    call(win._on_charge_shift_clicked)
    assert "[校准] 当前样本有效位移 +0.00 eV 已应用" in win.statusBar().currentMessage()
