"""按样本组织的光谱导航；区域选择只传递输入列表索引。"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QEvent, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QLineEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from autoxps.core.context import sample_key, sample_label
from autoxps.core.results import comparable_fraction_gap
from autoxps.gui.theme import COLORS

_INDEX_ROLE = Qt.ItemDataRole.UserRole
_SEARCH_ROLE = Qt.ItemDataRole.UserRole + 1


def _source_path(region) -> str:
    return str(region.meta.get("source_path") or region.meta.get("source") or "")


def _needs_review(result) -> bool:
    try:
        r_squared = float(result["refined"].r_squared)
        gap = comparable_fraction_gap(result)
        if gap is None:
            return True
        return not np.isfinite([r_squared, gap]).all() or r_squared < .95 or gap > .20
    except (AttributeError, KeyError, TypeError, ValueError):
        return True


def _analysis_status(result) -> tuple[str, str]:
    if result is None:
        return "未分析", COLORS["text_secondary"]
    if result.get("refined") is None:
        return "CNN 估计", COLORS["primary"]
    if _needs_review(result):
        return "拟合待复核", COLORS["warn"]
    return "已精修", COLORS["success"]


class WorkspaceNavigation(QWidget):
    """独立导航部件；程序同步选择不触发 regionSelected。"""

    regionSelected = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("workspaceNavigation")
        self._regions = []
        self._items = {}
        self._groups = {}
        self._current_index = -1
        self._title = QLabel("样本与光谱")
        self._title.setObjectName("navigationTitle")
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索样本、区域或来源")
        self.search.setAccessibleName("搜索样本、区域或来源")
        self.search.setClearButtonEnabled(True)
        self.tree = self._build_tree()
        self._summary = QLabel("尚未导入数据")
        self._summary.setObjectName("navigationSummary")
        self._summary.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 14, 12, 10)
        layout.setSpacing(9)
        layout.addWidget(self._title)
        layout.addWidget(self.search)
        layout.addWidget(self.tree, 1)
        layout.addWidget(self._summary)
        self.search.textChanged.connect(self._filter)
        self.tree.currentItemChanged.connect(self._on_current_item)
        self.tree.viewport().installEventFilter(self)

    def _build_tree(self):
        tree = QTreeWidget()
        tree.setAccessibleName("样本与区域导航")
        tree.setHeaderLabels(["样本 / 区域", "状态"])
        tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        tree.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        tree.setUniformRowHeights(True)
        tree.setIndentation(16)
        tree.setAnimated(False)
        tree.header().setStretchLastSection(False)
        tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        return tree

    def set_regions(self, regions, analyses) -> None:
        """刷新分组与状态，保留搜索以及仍在列表中的当前光谱。"""
        previous = self._selected_region()
        self._regions = list(regions)
        with QSignalBlocker(self.tree):
            self.tree.clear()
            self._items = {}
            self._groups = {}
            self._populate(analyses)
            self._restore_selection(previous)
            self._filter(self.search.text())

    def _selected_region(self):
        if 0 <= self._current_index < len(self._regions):
            return self._regions[self._current_index]
        return None

    def _populate(self, analyses) -> None:
        for index, region in enumerate(self._regions):
            key = sample_key(region)
            if key not in self._groups:
                group = QTreeWidgetItem(self.tree, [sample_label(region)])
                group.setExpanded(True)
                self._groups[key] = group
            group = self._groups[key]
            self._items[index] = self._make_region_item(group, region, index, analyses.get(id(region)))
        for group in self._groups.values():
            self._describe_group(group)

    def _make_region_item(self, group, region, index, result):
        status, color = _analysis_status(result)
        item = QTreeWidgetItem(group, [region.name, status])
        item.setData(0, _INDEX_ROLE, index)
        source = _source_path(region)
        item.setData(0, _SEARCH_ROLE, f"{group.text(0)}\n{region.name}\n{source}".casefold())
        tooltip = source or "未记录来源路径"
        item.setToolTip(0, "\n".join(filter(None, [tooltip, region.meta.get("identity_warning", "")])))
        item.setToolTip(1, status)
        item.setForeground(1, QColor(color))
        return item

    def _describe_group(self, group) -> None:
        group.setText(1, f"{group.childCount()} 个区域")
        paths = dict.fromkeys(group.child(i).toolTip(0) for i in range(group.childCount()))
        group.setToolTip(0, "\n".join(paths))
        font = group.font(0)
        font.setBold(True)
        group.setFont(0, font)

    def _restore_selection(self, previous) -> None:
        for index, region in enumerate(self._regions):
            if region is previous:
                self.set_current(index)
                return
        self.set_current(self._current_index)

    def set_current(self, index) -> None:
        """同步选中项；无效索引清除选择，不改变检索词、不发送信号。"""
        item = self._items.get(index)
        with QSignalBlocker(self.tree):
            self.tree.setCurrentItem(item)
            self._current_index = index if item is not None else -1
            if item is not None:
                item.parent().setExpanded(True)
                self.tree.scrollToItem(item)

    def _on_current_item(self, current, previous) -> None:
        if current is None:
            return
        index = current.data(0, _INDEX_ROLE)
        if index is not None:
            self._current_index = index
            self.regionSelected.emit(index)

    def eventFilter(self, watched, event):
        if watched is self.tree.viewport() and event.type() == QEvent.Type.MouseButtonPress:
            self._activate_current_click(event)
        return super().eventFilter(watched, event)

    def _activate_current_click(self, event) -> None:
        """已选项点击也代表激活；新项仍由 currentItemChanged 发出一次。"""
        if event.button() != Qt.MouseButton.LeftButton:
            return
        item = self.tree.itemAt(event.position().toPoint())
        if item is not None and item is self.tree.currentItem():
            self._on_current_item(item, None)

    def _filter(self, text) -> None:
        query = text.strip().casefold()
        visible = 0
        for group in self._groups.values():
            count = self._filter_group(group, query)
            visible += count
            group.setHidden(count == 0)
        self._summary.setText(self._summary_text(visible))

    def _filter_group(self, group, query) -> int:
        visible = 0
        for offset in range(group.childCount()):
            item = group.child(offset)
            matches = query in item.data(0, _SEARCH_ROLE)
            item.setHidden(not matches)
            visible += int(matches)
        if query:
            group.setExpanded(True)
        return visible

    def _summary_text(self, visible) -> str:
        if not self._regions:
            return "尚未导入数据"
        if visible == 0:
            return "没有匹配的样本或区域"
        return f"{len(self._groups)} 个样本 · {visible} / {len(self._regions)} 个区域"
