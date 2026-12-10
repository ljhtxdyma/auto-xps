"""真实 Qt 操作、设置持久化、自定义模型与旧会话兼容回归。"""
from __future__ import annotations

import json
from operator import getitem
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QFileDialog, QListWidget, QToolBar,
)

from autoxps.core.session import read_workspace, save_workspace
from autoxps.fit.refine import RefineResult
from autoxps.gui import main_window as mw
from autoxps.gui.workspace import restore_workspace, snapshot_state
from autoxps.ml.families import MODEL_FAMILIES
from autoxps.ml.predict import PhasePredictor
from contracts import call, child_environment, raises, require


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qapp, tmp_path):
    win = call(mw.MainWindow)
    for name, scale in (("Co2p", 1), ("Cu2p", 10)):
        path = tmp_path / f"{name}.csv"
        np.savetxt(path, [[779, 10 * scale], [780, 20 * scale], [781, 10 * scale]],
                   delimiter=",")
        call(win.load_file, path)
    require(len(win._regions) == 2, "夹具导入的两条谱应全部进入工作区")  # 失败由 conftest 在调用阶段以断言报出
    require(win._tabs.count() == 3, "夹具导入后应有两个区域页和日志页")  # 区域页被误删时用例对空页取属性
    win.show()
    qapp.processEvents()
    yield win
    win.close()
    qapp.processEvents()


def test_settings_preserve_native_default_without_reading_or_writing_it(monkeypatch):
    monkeypatch.delenv("AUTOXPS_SETTINGS_FILE")
    settings = call(mw._settings)
    assert settings.format() == QSettings.NativeFormat
    assert settings.organizationName() == "AutoXPS"
    assert settings.applicationName() == "GUI"


@pytest.mark.parametrize("path", ["relative.ini", "", "C:relative.ini"])
def test_settings_reject_nonabsolute_override(monkeypatch, path):
    monkeypatch.setenv("AUTOXPS_SETTINGS_FILE", path)
    raises(ValueError, mw._settings, match="绝对路径")


@pytest.mark.parametrize("use_file", [False, True])
def test_settings_real_ini_persists_across_processes(tmp_path, monkeypatch, use_file):
    directory = tmp_path / "中文 含空格"
    directory.mkdir()
    settings_path = directory / "界面.ini"
    monkeypatch.setenv("AUTOXPS_SETTINGS_FILE", str(settings_path))
    source = directory / "谱.csv" if use_file else directory
    if use_file:
        source.write_text("780,100\n781,200\n", encoding="utf-8")
    assert call(mw._last_open_dir) == ""
    call(mw._remember_dir, source)
    settings = call(mw._settings)
    settings.sync()
    assert settings.status() == QSettings.NoError
    assert settings.format() == QSettings.IniFormat and not settings.fallbacksEnabled()
    assert Path(settings.fileName()) == settings_path and settings_path.is_file()
    # 新解释器必须从磁盘回读；没有注入任何 QSettings mock 或缓存。子进程跑本进程导入的那份源码。
    code = (
        "import json; import autoxps._prelude; "
        "from autoxps.gui.main_window import _last_open_dir, _settings; "
        "print(json.dumps({'directory': _last_open_dir(), 'settings': _settings().fileName()}))"
    )
    process = subprocess.run([sys.executable, "-c", code], env=child_environment(),
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
    assert process.returncode == 0, process.stderr
    restored = json.loads(process.stdout)
    assert Path(restored["directory"]) == directory
    assert Path(restored["settings"]) == settings_path


def test_ctrl_o_and_toolbar_open_each_dispatch_once(window, qapp, tmp_path, monkeypatch):
    source = tmp_path / "C1s.csv"
    source.write_text("284,10\n285,20\n286,10\n", encoding="utf-8")
    requests = []
    def choose(*args):
        requests.append(args)
        return [str(source)], ""
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", choose)
    window.activateWindow()
    window.setFocus()
    qapp.processEvents()
    actions = [action for action in window.findChildren(QAction)
               if action.shortcut() == QKeySequence("Ctrl+O")]
    assert len(actions) == 1
    QTest.keyClick(window, Qt.Key_O, Qt.ControlModifier)
    qapp.processEvents()
    assert len(requests) == 1 and len(window._regions) == 3
    toolbar = call(next, (bar for bar in window.findChildren(QToolBar) if bar.windowTitle() == "主工具栏"))
    action = call(next, (action for action in toolbar.actions() if action.text() == "打开"))
    QTest.mouseClick(toolbar.widgetForAction(action), Qt.LeftButton)
    assert len(requests) == 2 and len(window._regions) == 4
    assert [region.name for region in window._regions[-2:]] == ["C1s", "C1s"]


@pytest.mark.parametrize("overrides", ["model", "references", "both"])
def test_constructor_overrides_load_real_co_model_and_keep_other_families(
        qapp, tmp_path, monkeypatch, overrides):
    default_model, default_refs = MODEL_FAMILIES["co2p"]
    custom_model, custom_refs = tmp_path / "model", tmp_path / "references"
    require(default_model.is_dir() and default_refs.is_dir(), "内置模型与参考谱目录应存在")
    shutil.copytree(default_model, custom_model)
    shutil.copytree(default_refs, custom_refs)
    kwargs = {}
    if overrides in ("model", "both"):
        kwargs["model_dir"] = custom_model
    if overrides in ("references", "both"):
        kwargs["refs_dir"] = custom_refs
    loads = []
    original_load = PhasePredictor.load
    def load(model, refs):
        loads.append((Path(model), Path(refs)))
        return original_load(model, refs)
    monkeypatch.setattr(PhasePredictor, "load", load)
    win = call(mw.MainWindow, **kwargs)
    try:
        from autoxps.core.model import XPSRegion
        regions = [call(XPSRegion, family, [779, 780, 781], [10, 20, 10])
                   for family in ("Co2p", "Cu2p", "Fe2p")]
        co = call(win._get_predictor, regions[0])
        assert co.library is not None and co.phases == co.library.phase_names
        assert call(win._get_predictor, regions[0]) is co
        call(win._get_predictor, regions[1])
        call(win._get_predictor, regions[2])
        expected_co = (kwargs.get("model_dir", default_model), kwargs.get("refs_dir", default_refs))
        assert loads == [expected_co, MODEL_FAMILIES["cu2p"], MODEL_FAMILIES["fe2p"]]
    finally:
        win.close()


def test_missing_custom_model_never_silently_loads_builtin(qapp, tmp_path):
    from autoxps.core.model import XPSRegion
    win = call(mw.MainWindow, model_dir=tmp_path / "missing")
    try:
        raises(FileNotFoundError, win._get_predictor, call(XPSRegion, "Co2p", [779, 780, 781], [10, 20, 10]))
        assert not win._predictors
    finally:
        win.close()


def choose_overlay_with_qt(win, mode):
    """在真实模态对话框里用键盘勾选，用鼠标接受或取消。"""
    errors = []
    interacted = []
    def interact():
        dialog = None
        try:
            dialog = next(widget for widget in win.findChildren(QDialog) if widget.isVisible())
            interacted.append(mode)
            items = dialog.findChild(QListWidget)
            if mode == "all":
                items.setCurrentRow(0)  # 当前区域1已勾选，再用空格勾选区域0。
                QTest.keyClick(items, Qt.Key_Space)
            elif mode == "empty":
                items.setCurrentRow(1)
                QTest.keyClick(items, Qt.Key_Space)
            buttons = dialog.findChild(QDialogButtonBox)
            which = QDialogButtonBox.Cancel if mode == "cancel" else QDialogButtonBox.Ok
            QTest.mouseClick(buttons.button(which), Qt.LeftButton)
        except Exception as exc:
            errors.append(exc)
            if dialog is not None:
                dialog.reject()
    def expired():
        errors.append(TimeoutError("叠加对话框交互超时"))
        for dialog in win.findChildren(QDialog):
            if dialog.isVisible():
                dialog.reject()
    timeout = QTimer(win)
    timeout.setSingleShot(True)
    timeout.timeout.connect(expired)
    timeout.start(5000)
    QTimer.singleShot(0, interact)
    action = next(action for action in win._vbar.actions() if action.text() == "叠加对比")
    try:
        QTest.mouseClick(win._vbar.widgetForAction(action), Qt.LeftButton)
    finally:
        timeout.stop()
    assert not errors, errors
    assert interacted == [mode]


@pytest.mark.parametrize("mode", ["cancel", "empty"])
@pytest.mark.parametrize("normalized", [False, True])
def test_overlay_cancel_and_empty_do_not_change_normalization(window, mode, normalized):
    action = window._view_actions["normalize"]
    if normalized:
        QTest.mouseClick(window._vbar.widgetForAction(action), Qt.LeftButton)
    choose_overlay_with_qt(window, mode)
    assert window._view_flags["normalize"] is normalized
    assert action.isChecked() is normalized
    assert not window.canvas._overlay_active


def test_overlay_enables_normalization_restores_and_exits_with_real_clicks(window, tmp_path):
    raw = [region.counts.copy() for region in window._regions]
    assert not window._view_flags["normalize"]
    choose_overlay_with_qt(window, "all")
    assert window.canvas._overlay_active
    assert window._view_flags["normalize"] and window._view_actions["normalize"].isChecked()
    assert [item.yData.max() for item in window.canvas._overlay_items] == [1., 1.]
    assert "归一化" in window._log.toPlainText()
    path = tmp_path / "叠加现场.json"
    call(save_workspace, path, window._regions, {}, window._session_sources, call(snapshot_state, window))
    QTest.mouseClick(window._vbar.widgetForAction(window._view_actions["normalize"]), Qt.LeftButton)
    assert [item.yData.max() for item in window.canvas._overlay_items] == [20., 200.]
    call(restore_workspace, window, call(read_workspace, path))
    assert window._view_flags["normalize"] and window._view_actions["normalize"].isChecked()
    assert [item.yData.max() for item in window.canvas._overlay_items] == [1., 1.]
    for expected, region in zip(raw, window._regions, strict=True):
        np.testing.assert_array_equal(region.counts, expected)
    tree = window._navigation.tree
    QTest.mouseClick(tree.viewport(), Qt.LeftButton,
                     pos=tree.visualItemRect(tree.currentItem()).center())
    assert not window.canvas._overlay_active and window.canvas._raw_item is not None
    assert window._view_flags["normalize"] and window._view_actions["normalize"].isChecked()


def test_fwhm_alias_and_old_workspace_field_preserve_numerical_value(window, tmp_path):
    region = window._current_region
    require(region is not None, "夹具切到区域页后应有当前区域")
    curve = region.counts / region.counts.max()
    refined = call(RefineResult, ["A"], np.array([1.]), .1, .42, .99,
                           curve, region.be, [("A", curve)], region.counts.max())
    assert refined.fwhm_eV == refined.sigma_eV == .42
    raises(AttributeError, setattr, refined, "fwhm_eV", 1.0)
    result = {"phases": ["A"], "fractions": np.array([1.]),
              "std": np.array([.01]), "refined": refined}
    call(window._on_analysis_done, result)
    assert "附加展宽 FWHM 0.42 eV" in window.canvas._summary_label.text()
    path = tmp_path / "旧现场.json"
    call(save_workspace, path, window._regions, window._analyses, [], call(snapshot_state, window))
    payload = json.loads(path.read_text(encoding="utf-8"))
    analyses = call(getitem, payload, "analyses")
    require(len(analyses) == 1, "保存的会话应带有一份分析结果")
    serialized = call(getitem, call(getitem, call(getitem, analyses, 0), "result"), "refined")
    require(isinstance(serialized, dict), "保存的会话应带有精修结果")  # 没有保存时按断言报出，不是测试代码里的 TypeError
    assert serialized["sigma_eV"] == .42 and "fwhm_eV" not in serialized
    serialized.pop("fraction_basis")  # 历史会话只有 sigma_eV，没有新基准声明。
    path.write_text(json.dumps(payload), encoding="utf-8")
    call(restore_workspace, window, call(read_workspace, path))
    loaded = window._last_analysis["refined"]
    require(isinstance(loaded, RefineResult), "恢复后的分析应带有精修结果")
    assert loaded.fwhm_eV == loaded.sigma_eV == .42
    np.testing.assert_array_equal(loaded.model_curve, curve)
    np.testing.assert_array_equal(loaded.fractions, refined.fractions)
    assert "附加展宽 FWHM 0.42 eV" in window.canvas._summary_label.text()
