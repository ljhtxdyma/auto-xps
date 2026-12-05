"""Navigation tests exercise real Qt selection, filtering, and result statuses."""
from __future__ import annotations

from types import SimpleNamespace

from operator import getitem

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication

from autoxps.core.model import XPSRegion
from autoxps.core.results import RAW_REFERENCE_BASIS
from autoxps.gui.navigation import WorkspaceNavigation, _analysis_status
from autoxps.gui.theme import COLORS, FONT_SIZE, apply_theme
from contracts import call, require


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def analysis(r_squared=.99, fractions=(.5, .5), refined_fractions=(.5, .5), phases=("A", "B")):
    return {"phases": ["A", "B"], "fractions": np.array(fractions),
            "std": np.array([.01, .01]),
            "refined": SimpleNamespace(r_squared=r_squared, phases=list(phases),
                                       fractions=np.array(refined_fractions),
                                       fraction_basis=RAW_REFERENCE_BASIS)}


@pytest.fixture
def panel(qapp, tmp_path):
    widget = call(WorkspaceNavigation)
    regions = []
    for name, sample in (("Cu2p", "alpha"), ("O1s", "alpha"), ("Cu2p", "beta"),
                         ("Fe2p", "beta"), ("Co2p", "gamma")):
        regions.append(call(XPSRegion, name, np.array([1., 2., 3.]), np.array([1., 2., 1.]),
                                 {"source_path": str(tmp_path / f"sample-{sample}.json"),
                                  "sample_id": sample}))
    results = {id(regions[1]): {"refined": None}, id(regions[2]): analysis(),
               id(regions[3]): analysis(r_squared=.94),
               id(regions[4]): analysis(refined_fractions=(.8, .2))}
    widget.set_regions(regions, results)
    widget.resize(390, 500)
    widget.show()
    qapp.processEvents()
    yield widget, regions, results
    widget.close()


def child_items(tree):
    return [tree.topLevelItem(group).child(child)
            for group in range(tree.topLevelItemCount())
            for child in range(tree.topLevelItem(group).childCount())]


def visible_indices(tree):
    return [item.data(0, Qt.ItemDataRole.UserRole) for item in child_items(tree)
            if not item.isHidden() and not item.parent().isHidden()]


def current_item(widget):
    """当前选中项；没有选中项时是断言失败，不是测试代码里的 AttributeError。"""
    current = call(call(getattr, widget.tree, "currentItem"))
    require(current is not None, "导航树里应有选中项")
    return current


def test_samples_preserve_original_names_identity_and_source(panel):
    widget, regions, _ = panel
    assert widget.tree.topLevelItemCount() == 3
    assert [widget.tree.topLevelItem(i).text(0) for i in range(3)] == ["sample-alpha", "sample-beta", "sample-gamma"]
    items = call(child_items, widget.tree)
    assert [item.text(0) for item in items] == [region.name for region in regions]
    assert [item.data(0, Qt.ItemDataRole.UserRole) for item in items] == list(range(5))
    assert [item.toolTip(0) for item in items] == [region.meta["source_path"] for region in regions]
    assert [item.text(1) for item in items] == ["未分析", "CNN 估计", "已精修", "拟合待复核", "拟合待复核"]
    assert items[3].foreground(1).color().name().upper() == COLORS["warn"]
    assert widget.tree.topLevelItem(0).text(1) == "2 个区域"


@pytest.mark.parametrize("query,expected", [
    ("ALPHA", [0, 1]), ("Cu2p", [0, 2]), ("sample-beta.json", [2, 3]),
    ("  O1s  ", [1]), ("not-present", []), ("", [0, 1, 2, 3, 4]),
])
def test_search_filters_sample_region_and_source(panel, query, expected):
    widget, _, _ = panel
    widget.search.setText(query)
    assert visible_indices(widget.tree) == expected
    assert widget.tree.topLevelItem(0).isHidden() == (not any(index < 2 for index in expected))
    if not expected:
        assert "没有匹配" in widget._summary.text()


def test_search_clear_restores_all_regions_without_selection_signal(panel):
    widget, _, _ = panel
    widget.set_current(0)
    spy = QSignalSpy(widget.regionSelected)
    widget.search.setText("gamma")
    assert visible_indices(widget.tree) == [4]
    widget.search.clear()
    assert visible_indices(widget.tree) == list(range(5))
    assert current_item(widget).data(0, Qt.ItemDataRole.UserRole) == 0
    assert spy.count() == 0


def test_programmatic_selection_and_refresh_have_no_feedback_loop(panel):
    widget, regions, results = panel
    spy = QSignalSpy(widget.regionSelected)
    widget.search.setText("beta")
    widget.set_current(2)
    widget.set_regions(regions, results)
    assert widget.search.text() == "beta"
    assert current_item(widget).data(0, Qt.ItemDataRole.UserRole) == 2
    assert spy.count() == 0
    widget.set_current(999)
    assert widget.tree.currentItem() is None and spy.count() == 0


def test_refresh_keeps_the_first_region_selected_when_the_order_changes(panel):
    """第 0 个区域也是有效选择：重排后选中项仍跟着原来那条谱，而不是退回第 0 个位置。"""
    widget, regions, results = panel
    widget.set_current(0)
    spy = QSignalSpy(widget.regionSelected)
    reordered = [regions[1], regions[2], regions[0], regions[3], regions[4]]
    widget.set_regions(reordered, results)
    assert current_item(widget).data(0, Qt.ItemDataRole.UserRole) == 2
    assert current_item(widget).toolTip(0) == regions[0].meta["source_path"]
    assert spy.count() == 0


def test_search_text_contains_the_sample_label_and_the_summary_counts_the_matches(qapp, tmp_path):
    """样本名不一定出现在来源路径里：按样本名检索也要能筛出它的区域；摘要写出匹配的区域数。"""
    widget = call(WorkspaceNavigation)

    def region(name, run, group):
        return call(XPSRegion, name, np.array([1., 2., 3.]), np.array([1., 2., 1.]),
                    {"source_path": str(tmp_path / f"{run}.vgz"), "group": group})

    regions = [region("Cu2p", "run7", "cathode-A"), region("O1s", "run7", "cathode-A"),
               region("Cu2p", "run8", "anode-B")]
    widget.set_regions(regions, {})
    assert widget.tree.topLevelItem(0).text(0) == "run7 · cathode-A"
    widget.search.setText("cathode")
    assert visible_indices(widget.tree) == [0, 1]
    assert widget._summary.text() == "2 个样本 · 2 / 3 个区域"
    widget.search.setText("run8")
    assert visible_indices(widget.tree) == [2]
    assert widget._summary.text() == "2 个样本 · 1 / 3 个区域"
    widget.close()


def test_status_tooltip_and_bold_sample_name_sit_in_their_own_columns(panel):
    """状态列的提示就是状态文字；加粗只作用于样本名列。"""
    widget, _, _ = panel
    items = call(child_items, widget.tree)
    assert [item.toolTip(1) for item in items] == ["未分析", "CNN 估计", "已精修", "拟合待复核", "拟合待复核"]
    group = widget.tree.topLevelItem(1)
    assert group.font(0).bold() and not group.font(1).bold()


def test_refresh_preserves_logical_region_when_order_changes(panel):
    widget, regions, results = panel
    widget.set_current(2)
    spy = QSignalSpy(widget.regionSelected)
    reordered = [regions[2], regions[0], regions[1], regions[3], regions[4]]
    widget.set_regions(reordered, results)
    assert current_item(widget).data(0, Qt.ItemDataRole.UserRole) == 0
    assert current_item(widget).toolTip(0) == regions[2].meta["source_path"]
    assert spy.count() == 0


def test_replacement_snapshot_preserves_valid_index_and_empty_clears_it(panel):
    widget, regions, _ = panel
    widget.set_current(1)
    replacement = [call(XPSRegion, region.name, region.be, region.counts, region.meta.copy()) for region in regions]
    widget.set_regions(replacement, {})
    assert current_item(widget).data(0, Qt.ItemDataRole.UserRole) == 1
    widget.set_regions([], {})
    assert widget.tree.currentItem() is None and widget.tree.topLevelItemCount() == 0
    assert widget._summary.text() == "尚未导入数据"


def test_mouse_and_keyboard_selection_emit_original_index_once(panel, qapp):
    widget, _, _ = panel
    items = call(child_items, widget.tree)
    spy = QSignalSpy(widget.regionSelected)
    QTest.mouseClick(widget.tree.viewport(), Qt.MouseButton.LeftButton,
                     pos=widget.tree.visualItemRect(items[0]).center())
    assert spy.count() == 1 and spy.at(0) == [0]
    QTest.keyClick(widget.tree, Qt.Key.Key_Down)
    assert spy.count() == 2 and spy.at(1) == [1]
    widget.tree.setCurrentItem(widget.tree.topLevelItem(1))
    assert spy.count() == 2  # Group rows never masquerade as a region.
    widget.tree.setCurrentItem(None)
    assert spy.count() == 2


def test_clicking_current_region_reactivates_once_and_other_region_is_not_duplicated(panel):
    widget, _, _ = panel
    widget.set_current(0)
    items = call(child_items, widget.tree)
    spy = QSignalSpy(widget.regionSelected)
    QTest.mouseClick(widget.tree.viewport(), Qt.MouseButton.LeftButton,
                     pos=widget.tree.visualItemRect(items[0]).center())
    assert spy.count() == 1 and spy.at(0) == [0]
    QTest.mouseClick(widget.tree.viewport(), Qt.MouseButton.LeftButton,
                     pos=widget.tree.visualItemRect(items[1]).center())
    assert spy.count() == 2 and spy.at(1) == [1]
    QTest.mouseClick(widget.tree.viewport(), Qt.MouseButton.RightButton,
                     pos=widget.tree.visualItemRect(items[1]).center())
    assert spy.count() == 2


def test_analysis_status_refresh_does_not_select_or_modify_results(panel):
    widget, regions, results = panel
    widget.set_current(1)
    results[id(regions[0])] = analysis()
    spy = QSignalSpy(widget.regionSelected)
    widget.set_regions(regions, results)
    assert call(getitem, call(child_items, widget.tree), 0).text(1) == "已精修"
    assert current_item(widget).data(0, Qt.ItemDataRole.UserRole) == 1
    assert spy.count() == 0 and results[id(regions[0])]["refined"].r_squared == .99


@pytest.mark.parametrize("result,expected", [
    (None, "未分析"), ({"refined": None}, "CNN 估计"),
    (analysis(r_squared=.95), "已精修"), (analysis(r_squared=.9499), "拟合待复核"),
    (analysis(refined_fractions=(.7, .3)), "已精修"),
    (analysis(refined_fractions=(.7001, .2999)), "拟合待复核"),
    (analysis(fractions=(.2, .8), refined_fractions=(.8, .2), phases=("B", "A")), "已精修"),
    (analysis(r_squared=float("nan")), "拟合待复核"),
    (analysis(refined_fractions=(float("inf"), .3)), "拟合待复核"),
    (analysis(phases=("unknown", "A")), "拟合待复核"),
])
def test_status_thresholds_align_phase_names_and_handle_bad_results(result, expected):
    assert call(_analysis_status, result)[0] == expected


def test_unknown_source_and_distinct_samples_with_same_label(qapp, tmp_path):
    widget = call(WorkspaceNavigation)
    unknown = call(XPSRegion, "survey", [1., 2.], [1., 1.])
    others = [call(XPSRegion, "Cu2p", [1., 2.], [1., 1.], {"source": str(tmp_path / folder / "same.csv")})
              for folder in ("first", "second")]
    widget.set_regions([unknown, *others], {})
    assert widget.tree.topLevelItemCount() == 3
    assert call(getitem, call(child_items, widget.tree), 0).toolTip(0) == "未记录来源路径"
    assert widget.tree.topLevelItem(1).text(0) == widget.tree.topLevelItem(2).text(0) == "same"
    assert widget.tree.topLevelItem(1).toolTip(0) != widget.tree.topLevelItem(2).toolTip(0)
    widget.close()


def test_theme_applies_ten_point_font_and_input_focus_style(qapp):
    old_font, old_stylesheet = qapp.font(), qapp.styleSheet()
    try:
        call(apply_theme, qapp)
        assert FONT_SIZE == 10 and qapp.font().pointSize() == 10
        widget = call(WorkspaceNavigation)
        assert widget.search.font().pointSize() == 10
        assert "QLineEdit:focus" in qapp.styleSheet() and "QTreeWidget:focus" in qapp.styleSheet()
        assert "QPushButton#sectionButton:checked" in qapp.styleSheet()
        widget.close()
    finally:
        qapp.setFont(old_font)
        qapp.setStyleSheet(old_stylesheet)
