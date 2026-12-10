"""统一导入报告在实际窗口和旧会话中的可见性及现场保留。"""
from pathlib import Path
from operator import getitem

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QFileDialog

from autoxps.core.context import sample_key
from autoxps.core.importers import file_dialog_filter
from autoxps.core.importers.reporting import ImportFailure, ImportIssue, ImportResult
from autoxps.core.model import XPSRegion
from autoxps.core.session import save_session
from autoxps.gui import main_window, workspace
from contracts import call, raises, require


@pytest.fixture
def window(tmp_path):
    app = QApplication.instance() or QApplication([])
    win = call(main_window.MainWindow)
    path = tmp_path / "existing.csv"
    path.write_text("770,10\n771,40\n772,20\n", encoding="utf-8")
    call(win.load_file, path)
    region, result = win._current_region, {"preserved": True}
    # 后续步骤依赖导入结果；契约失败时由 conftest 在调用阶段以断言报出。
    if require(region is not None, "夹具应先导入一条谱并选中它"):
        win._analyses[id(region)] = result
        win._last_analysis = result
        win._calibrations[call(sample_key, region)] = 1.25
    yield win
    win.close()
    app.processEvents()


def _state(win):
    return (tuple(map(id, win._regions)), id(win._current_region), id(win._last_analysis),
            dict(win._analyses), list(win._session_sources), dict(win._calibrations),
            win._tabs.count(), win._tabs.currentIndex())


def _region(path, sample="stable-sample"):
    return call(XPSRegion, "Co2p", np.array([770., 771., 772.]), np.array([11., 53., 27.]),
                     meta={"source_path": str(path.resolve()), "sample_id": sample})


def _issue(path, severity="warning", message="原始强度单位未声明"):
    return call(ImportIssue, str(path.resolve()), "test_" + severity, severity, message)


def _partial_report(tmp_path):
    leaf = tmp_path / "actual.vgd"
    report = call(ImportResult, [_region(leaf)], imported_files=[str(leaf.resolve())], issues=[
        _issue(leaf), _issue(tmp_path / "broken.vgd", "error", "数据损坏"),
        _issue(tmp_path / "notes.md", "info", "格式未登记"),
    ])
    return report


def _raise(exc):
    raise exc


def test_partial_directory_feedback_follows_workspace_update(window, tmp_path):
    folder = tmp_path / "batch"
    folder.mkdir()
    (folder / "C1s.csv").write_text("280,11\n281,53\n282,27\n", encoding="utf-8")
    (folder / "broken.csv").write_text("280,11\nbroken\n282,27\n", encoding="utf-8")
    (folder / "notes.md").write_text("acquisition note", encoding="utf-8")
    before = dict(window._analyses)
    window.load_file(folder)
    assert len(window._regions) == 2 and window._analyses == before
    assert "成功 1 文件 / 1 条谱；失败 1；跳过 1；提示 0" in window.statusBar().currentMessage()
    log = window._log.toPlainText()
    assert str((folder / "broken.csv").resolve()) in log
    assert str((folder / "notes.md").resolve()) in log
    assert log.rfind("成功 1 文件 / 1 条谱；失败 1") > log.rfind("read_failed")


def test_report_warnings_keep_actual_source_identity(window, tmp_path, monkeypatch):
    report = _partial_report(tmp_path)
    original_source = report[0].meta["source_path"]
    monkeypatch.setattr(main_window, "sniff_and_import", lambda path: report)
    window.load_file(tmp_path / "project.vgx")
    imported = window._regions[-1]
    assert imported.meta["source_path"] == original_source
    assert call(sample_key, imported) == "stable-sample"
    require(window._session_sources, "导入后应记下数据源，供保存会话使用")  # 没有记下时按断言报出，不是 IndexError
    assert window._session_sources[-1] == str((tmp_path / "project.vgx").resolve())
    log = window._log.toPlainText()
    assert log.count("原始强度单位未声明") == 1
    assert f"[warning] {original_source}:" in log
    assert report.summary() in window.statusBar().currentMessage()


@pytest.mark.parametrize("summary_in_error", [False, True])
def test_failed_report_is_visible_without_changing_workspace(window, tmp_path, monkeypatch,
                                                           summary_in_error):
    report = call(ImportResult, issues=[_issue(tmp_path / "bad.vgd", "error", "缺少能量轴"),
                                  _issue(tmp_path / "notes.md", "info")])
    message = "没有有效光谱" + (report.summary() if summary_in_error else "")
    monkeypatch.setattr(main_window, "sniff_and_import",
                        lambda path: _raise(ImportFailure(message, report)))
    before = _state(window)
    window.load_file(tmp_path / "broken-project")
    assert _state(window) == before
    assert "缺少能量轴" in window._log.toPlainText()
    status = window.statusBar().currentMessage()
    assert "导入失败" in status and status.count(report.summary()) == 1


def test_unexpected_import_error_has_diagnostics_and_preserves_workspace(window, tmp_path,
                                                                       monkeypatch):
    monkeypatch.setattr(main_window, "sniff_and_import",
                        lambda path: _raise(RuntimeError("reader implementation defect")))
    before = _state(window)
    window.load_file(tmp_path / "data.csv")
    assert _state(window) == before
    assert "[内部错误] [导入失败] RuntimeError" in window.statusBar().currentMessage()
    assert "Traceback (most recent call last)" in window._log.toPlainText()
    assert "reader implementation defect" in window._log.toPlainText()


@pytest.mark.parametrize("empty", [False, True])
def test_plain_list_import_remains_compatible(window, tmp_path, monkeypatch, empty):
    regions = [] if empty else [_region(tmp_path / "legacy.csv")]
    monkeypatch.setattr(main_window, "sniff_and_import", lambda path: regions)
    before = _state(window)
    window.load_file(tmp_path / "legacy.csv")
    if empty:
        assert _state(window) == before
        assert "有效光谱" in window.statusBar().currentMessage()
    else:
        assert len(window._regions) == 2
        assert "成功 1 文件 / 1 条谱" in window.statusBar().currentMessage()


def test_open_dialog_uses_registered_extensions(window, monkeypatch):
    supplied = []
    monkeypatch.setattr(QFileDialog, "getOpenFileNames",
                        lambda *args: (supplied.append(args[-1]) or ([], "")))
    window.open_file_dialog()
    assert supplied == [call(file_dialog_filter)]
    for extension in (".pro", ".dset", ".vamas", ".npl", ".asc", ".dat", ".xlsm"):
        assert "*" + extension in supplied[0]


def test_legacy_partial_sources_retain_reports_before_extend(tmp_path, monkeypatch):
    report = _partial_report(tmp_path)
    good, missing = str(tmp_path / "project.vgx"), str(tmp_path / "missing.csv")
    monkeypatch.setattr(workspace, "sniff_and_import",
                        lambda path: report if path == good else _raise(FileNotFoundError("已移动")))
    packed = call(workspace.load_legacy, [good, missing])
    data, note = call(getitem, packed, 0), call(getitem, packed, 1)
    assert "恢复 1/2 个导入路径" in note and report.summary() in note
    assert "已移动" in note
    assert data["sources"] == [good] and data["regions"] == list(report)
    assert call(sample_key, data["regions"][0]) == "stable-sample"
    assert len(data["import_details"]) == 4
    assert any("数据损坏" in line for line in data["import_details"])


def test_legacy_issue_details_deduplicate_actual_source(tmp_path, monkeypatch):
    report = _partial_report(tmp_path)
    monkeypatch.setattr(workspace, "sniff_and_import", lambda path: report)
    packed = call(workspace.load_legacy, [str(tmp_path / "A.vgx"), str(tmp_path / "B.vgx")])
    data, note = call(getitem, packed, 0), call(getitem, packed, 1)
    assert len(data["regions"]) == 2  # 不删除明确要求再次导入的谱。
    assert len(data["import_details"]) == 3
    assert note.count("原始强度单位未声明") == 0  # 逐文件详情单独写日志。


@pytest.mark.parametrize("empty", [False, True])
def test_legacy_plain_list_results_are_supported(tmp_path, monkeypatch, empty):
    regions = [] if empty else [_region(tmp_path / "data.csv")]
    monkeypatch.setattr(workspace, "sniff_and_import", lambda path: regions)
    if empty:
        raises(ValueError, workspace.load_legacy, [str(tmp_path / "data.csv")], match="原工作现场已保留.*没有光谱")
    else:
        packed = call(workspace.load_legacy, [str(tmp_path / "data.csv")])
        data, note = call(getitem, packed, 0), call(getitem, packed, 1)
        assert data["regions"] == regions and data["import_details"] == []
        assert "成功 1 文件 / 1 条谱" in note


def test_all_failed_legacy_retains_file_diagnostics(tmp_path, monkeypatch):
    report = call(ImportResult, issues=[_issue(tmp_path / "damaged.vgd", "error", "属性字段截断")])
    monkeypatch.setattr(workspace, "sniff_and_import",
                        lambda path: _raise(ImportFailure("工程损坏", report)))
    message = str(raises(ValueError, workspace.load_legacy, [str(tmp_path / "project.vgx")]))
    assert "原工作现场已保留" in message and report.summary() in message
    assert "属性字段截断" in message and str((tmp_path / "damaged.vgd").resolve()) in message


def test_legacy_restore_displays_partial_details_and_final_summary(window, tmp_path, monkeypatch):
    report = _partial_report(tmp_path)
    path = call(save_session, tmp_path / "session.json", [str(tmp_path / "project.vgx")])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    monkeypatch.setattr(workspace, "sniff_and_import", lambda source: report)
    call(window._on_open_session)
    assert len(window._regions) == 1 and window._regions[0] is report[0]
    assert report.summary() in window.statusBar().currentMessage()
    log = window._log.toPlainText()
    assert "原始强度单位未声明" in log and "数据损坏" in log
    assert log.rfind("test_warning") < log.rfind("[会话]")


def test_legacy_internal_error_aborts_before_replacing_existing_workspace(window, tmp_path,
                                                                        monkeypatch):
    good = str(tmp_path / "first.csv")
    report = _partial_report(tmp_path)
    path = call(save_session, tmp_path / "session.json", [good, str(tmp_path / "defective.csv")])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    monkeypatch.setattr(workspace, "sniff_and_import",
                        lambda source: report if source == good else _raise(RuntimeError("defect")))
    before = _state(window)
    call(window._on_open_session)
    assert _state(window) == before
    assert "[内部错误]" in window.statusBar().currentMessage()
    assert "RuntimeError: defect" in window._log.toPlainText()
    assert "Traceback" in window._log.toPlainText()


def test_uncaught_exception_puts_its_whole_traceback_in_the_processing_record(window,
                                                                             preserved_entry_globals):
    """没被界面动作捕获的异常走全局异常钩子：窗口版没有控制台，处理记录是使用者能拿到的全部报错信息。"""
    import sys
    import weakref

    from autoxps import __main__ as entry

    entry._WINDOW_REF = weakref.ref(window)
    call(entry._install_excepthook)
    try:
        _raise(ValueError("uncaught"))
    except ValueError as exc:
        sys.excepthook(type(exc), exc, exc.__traceback__)
    assert "[内部错误] ValueError: uncaught" in window.statusBar().currentMessage()
    log = window._log.toPlainText()
    record = log[log.rindex("[内部错误] ValueError: uncaught"):]
    assert "Traceback (most recent call last)" in record
    assert ", in _raise" in record and "raise exc" in record
    assert record.rstrip().endswith("ValueError: uncaught")
