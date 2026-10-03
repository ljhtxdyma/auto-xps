"""工作现场的追加、快照和恢复；先验证文件，再一次性替换窗口状态。"""
from pathlib import Path

from PySide6.QtCore import QSignalBlocker

from autoxps.core.context import bind_source, sample_key, sample_label
from autoxps.core.importers import sniff_and_import
from autoxps.core.results import aligned_refined_fractions


def clear_identification(win) -> None:
    for index in reversed(range(win._tabs.count())):
        if win._tabs.tabText(index) == "元素归属":
            page = win._tabs.widget(index)
            win._tabs.removeTab(index)
            page.deleteLater()
    win._identify = None


def append_regions(win, regions, source) -> None:
    first = len(win._regions)
    prepared = [bind_source(region, source) for region in regions]
    labels = [sample_label(region) for region in prepared]
    with QSignalBlocker(win._tabs):
        for region, label in zip(prepared, labels):
            _add_region_page(win, region, label)
    if source not in win._session_sources:
        win._session_sources.append(source)
    clear_identification(win)
    win._refresh_navigation()
    win._tabs.setCurrentIndex(first)
    win._on_tab_changed(first)


def _add_region_page(win, region, label) -> None:
    from autoxps.gui.main_window import _table_page

    win._regions.append(region)
    table = win._make_table()
    win._region_tables.append(table)
    win._tabs.insertTab(len(win._region_tables) - 1, _table_page(table),
                        f"{label} · {region.name}")


def snapshot_state(win) -> dict:
    indices = {id(region): index for index, region in enumerate(win._regions)}
    tab = win._tabs.currentIndex()
    if tab >= len(win._regions):
        tab = "identify" if win._tabs.tabText(tab) == "元素归属" else "log"
    return {
        "sample_keys": [sample_key(region) for region in win._regions],
        "calibrations": dict(win._calibrations),
        "current_tab": tab,
        "current_region": indices.get(id(win._current_region), 0),
        "view_flags": dict(win._view_flags),
        "overlay_indices": [indices[id(region)] for region in win.canvas._overlay_regions],
        "view_range": win.canvas._plot.viewRange(),
        "identify_rows": win._identify_rows() if win._identify is not None else [],
    }


def import_report_lines(report) -> list[str]:
    """保留实际来源的诊断；兼容第三方及旧测试返回的普通列表。"""
    return list(dict.fromkeys(
        f"[{issue.severity}] {issue.path}: {issue.message} ({issue.code})"
        for issue in getattr(report, "issues", ())
    ))


def import_summary(regions) -> str:
    summarize = getattr(regions, "summary", None)
    if callable(summarize):
        return summarize()
    return f"成功 1 文件 / {len(regions)} 条谱；失败 0；跳过 0；提示 0"


def _legacy_import(source):
    try:
        imported = sniff_and_import(source)
        if not imported:
            raise ValueError("没有光谱")
    except (ValueError, OSError) as exc:
        report = getattr(exc, "report", None)
        if report is not None:
            return [], import_summary(report), import_report_lines(report)
        return [], str(exc), [f"[error] {Path(source).resolve()}: {exc}"]
    return imported, import_summary(imported), import_report_lines(imported)


def load_legacy(sources) -> tuple[dict, str]:
    regions, restored, summaries, details = [], [], [], []
    for source in sources:
        imported, summary, messages = _legacy_import(source)
        summaries.append(f"{Path(source).name}: {summary}")
        details.extend(messages)
        if imported:
            regions.extend(bind_source(region, source) for region in imported)
            restored.append(source)
    details = list(dict.fromkeys(details))
    if not regions:
        raise ValueError("会话未恢复任何光谱；原工作现场已保留。"
                         + "；".join(summaries + details))
    from autoxps.core.session import normalize_state

    data = {"regions": regions, "analyses": {}, "sources": restored,
            "state": normalize_state({}, regions), "import_details": details}
    note = f"恢复 {len(restored)}/{len(sources)} 个导入路径；" + "；".join(summaries)
    return data, note


def restore_workspace(win, data) -> None:
    state = data["state"]
    labels = [sample_label(region) for region in data["regions"]]
    with QSignalBlocker(win._tabs):
        _clear_workspace(win)
        for region, label in zip(data["regions"], labels):
            _add_region_page(win, region, label)
        win._analyses = data["analyses"]
        win._session_sources = list(data["sources"])
        win._calibrations = dict(state["calibrations"])
        _restore_view_flags(win, state["view_flags"])
        _restore_tables(win)
        _restore_identification(win, state["identify_rows"])
        win._tabs.setCurrentIndex(state["current_region"])
    win._on_tab_changed(state["current_region"])
    win._refresh_navigation()
    _restore_plot(win, state)
    _restore_selected_tab(win, state["current_tab"])


def _clear_workspace(win) -> None:
    clear_identification(win)
    for index in reversed(range(len(win._region_tables))):
        page = win._tabs.widget(index)
        win._tabs.removeTab(index)
        page.deleteLater()
    win._regions = []
    win._region_tables = []
    win._analyses = {}
    win._current_region = None
    win._last_analysis = None
    win.canvas._clear_overlay()
    win.canvas.hide_summary()


def _restore_view_flags(win, flags) -> None:
    win._view_flags = dict(flags)
    actions = [action for action in win._vbar.actions() if action.isCheckable()]
    for action, key in zip(actions, ("raw", "components", "model", "residual", "smooth", "normalize")):
        action.setChecked(flags[key])


def _restore_tables(win) -> None:
    for index, region in enumerate(win._regions):
        result = win._analyses.get(id(region))
        if result is not None:
            win._tabs.setCurrentIndex(index)
            win._fill_table(result["phases"], result["fractions"], result["std"],
                            aligned_refined_fractions(result))


def _restore_identification(win, rows) -> None:
    if not rows:
        return
    from autoxps.gui.main_window import _identify_cell

    table = win._identify_table()
    table.setRowCount(len(rows))
    for row, values in enumerate(rows):
        for col, value in enumerate(values):
            table.setItem(row, col, _identify_cell(str(value), col))


def _restore_plot(win, state) -> None:
    if state["overlay_indices"]:
        picked = [win._regions[index] for index in state["overlay_indices"]]
        win.canvas.show_overlay(picked)
        win._render_current()
    if state["view_range"] is not None:
        x_range, y_range = state["view_range"]
        win.canvas._plot.setRange(xRange=x_range, yRange=y_range, padding=0)


def _restore_selected_tab(win, tab) -> None:
    if isinstance(tab, int):
        win._tabs.setCurrentIndex(tab)
        return
    label = "元素归属" if tab == "identify" else "日志"
    if tab == "identify":
        win._identify_table()
    for index in range(win._tabs.count()):
        if win._tabs.tabText(index) == label:
            win._tabs.setCurrentIndex(index)
            return
