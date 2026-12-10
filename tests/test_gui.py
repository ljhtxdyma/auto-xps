"""GUI 冒烟测试（offscreen）。"""
from pathlib import Path
from operator import getitem

import numpy as np
import pytest

from autoxps.core.importers import sniff_and_import
from contracts import call, child_environment, raises, require
from table_views import cell, cell_text, current_table

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def _window(qapp):
    from autoxps.gui.main_window import MainWindow

    return call(MainWindow)


def load(win, path, expected):
    """导入并确认谱数：界面把导入失败转成状态栏提示而不抛异常，必须断言动作已生效。
    标签页也一并确认：每条谱一页，外加日志页；页面被误删时在这里报出，而不是在用例里对空页取属性。"""
    call(win.load_file, path)
    assert len(win._regions) == expected, f"导入 {Path(path).name} 后应有 {expected} 条谱，实际 {len(win._regions)}"
    assert win._tabs.count() == expected + 1, f"导入 {Path(path).name} 后应有 {expected + 1} 个标签页，实际 {win._tabs.count()}"


def test_window_loads_csv_and_shows_region(qapp, tmp_path):
    win = _window(qapp)
    f = tmp_path / "Co2p_test.csv"
    f.write_text("780.0,100\n780.1,200\n780.2,150\n", encoding="utf-8")
    load(win, f, 1)
    assert win._tabs.count() == 2  # 区域页 + 日志页
    assert win._tabs.tabText(0).endswith("Co2p_test")
    win._tabs.setCurrentIndex(0)
    assert win._current_region is not None
    assert win._current_region.n_points == 3
    assert win.current_table() is not None


def test_window_import_failure_logs(qapp, tmp_path):
    win = _window(qapp)
    bad = tmp_path / "bad.xyz"
    bad.write_text("x", encoding="utf-8")
    call(win.load_file, bad)
    assert win._tabs.count() == 1  # 仅日志页
    assert "导入失败" in win._log.toPlainText()


def test_analysis_result_fills_table(qapp, tmp_path):
    win = _window(qapp)
    f = tmp_path / "r.csv"
    f.write_text("780.0,100\n780.1,200\n780.2,150\n", encoding="utf-8")
    load(win, f, 1)
    win._tabs.setCurrentIndex(0)
    result = {
        "phases": ["Co metal", "CoO", "Co3O4"],
        "fractions": np.array([0.2, 0.5, 0.3]),
        "std": np.array([0.01, 0.02, 0.01]),
        "grid": np.linspace(770, 840, 701),
        "spectrum": np.ones(701),
    }
    call(win._on_analysis_done, result)
    table = current_table(win)
    assert table.rowCount() == 3
    assert cell_text(table, 1, 0) == "CoO"
    assert cell_text(table, 1, 1) == "0.50"
    assert cell_text(table, 0, 2) == "±0.01"


def test_analyze_without_region_warns(qapp):
    win = _window(qapp)
    call(win._on_analyze_clicked)
    assert "先在左侧选择" in win._log.toPlainText()


def _mini_model_dir(tmp_path):
    from autoxps.knowledge.library import ReferenceLibrary
    from autoxps.ml.models import RegressionCNN
    from autoxps.ml.train import train
    from autoxps.sim.dataset import generate

    refs = Path(__file__).parents[1] / "data" / "references"
    h5 = call(generate, call(ReferenceLibrary.load, refs), n=48, seed=9, out_path=tmp_path / "m.h5")
    out = tmp_path / "model"
    call(train, call(RegressionCNN, 701, 3), h5, epochs=2, batch_size=16, out_dir=out, seed=0)
    return out


def test_safe_refine_branches(tmp_path):
    """library 缺失→None；平坦谱异常→None；正常→RefineResult。"""
    from autoxps.core.model import XPSRegion
    from autoxps.fit.refine import RefineResult
    from autoxps.gui.workers import AnalysisWorker
    from autoxps.knowledge.library import ReferenceLibrary
    from autoxps.ml.models import RegressionCNN
    from autoxps.ml.predict import PhasePredictor

    refs = Path(__file__).parents[1] / "data" / "references"
    lib = call(ReferenceLibrary.load, refs)
    predictor = call(PhasePredictor,
        call(RegressionCNN, 701, 3), lib.phase_names, lib.grid, library=lib
    )
    matrix = lib.matrix()
    matrix = matrix / matrix.max(axis=1, keepdims=True)
    good = call(XPSRegion,
        name="g", be=lib.grid, counts=(matrix.T @ [0.3, 0.4, 0.3]) * 300
    )
    flat = call(XPSRegion, name="f", be=lib.grid, counts=np.full(701, 100.0))

    w = call(AnalysisWorker, predictor, good)
    assert isinstance(call(w._safe_refine, np.array([0.3, 0.4, 0.3])), RefineResult)
    w2 = call(AnalysisWorker, predictor, flat)
    assert call(w2._safe_refine, np.array([0.3, 0.3, 0.4])) is None

    no_lib = call(PhasePredictor, call(RegressionCNN, 701, 3), lib.phase_names, lib.grid)
    w3 = call(AnalysisWorker, no_lib, good)
    assert call(w3._safe_refine, None) is None


def test_export_button_requires_analysis(qapp):
    win = _window(qapp)
    call(win._on_export_clicked)
    assert "先完成一次分析" in win._log.toPlainText()


def test_export_button_writes_report(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    from autoxps.core.model import XPSRegion

    out = tmp_path / "Co2p_report.xlsx"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(out), ""))
    )
    win = _window(qapp)
    region = call(XPSRegion,
        name="Co2p",
        be=np.linspace(770, 840, 701),
        counts=np.abs(np.random.default_rng(0).normal(50, 10, 701)),
    )
    win._current_region = region
    win._last_analysis = {
        "phases": ["Co metal", "Co3O4", "CoO"],
        "fractions": np.array([0.2, 0.5, 0.3]),
        "std": np.array([0.01, 0.02, 0.01]),
        "refined": None,
    }
    win._regions = [region]
    win._analyses[id(region)] = win._last_analysis
    call(win._on_export_clicked)
    assert out.exists()
    assert "导出" in win._log.toPlainText()


def test_analyze_button_full_path(qapp, tmp_path, monkeypatch):
    """选区 → 点按钮 → worker → 表格与日志更新（真实迷你模型）。"""
    import time

    from PySide6.QtCore import QCoreApplication
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from autoxps.gui.main_window import MainWindow
    from autoxps.ml.predict import PhasePredictor

    model_dir = _mini_model_dir(tmp_path)
    refs_dir = Path(__file__).parents[1] / "data" / "references"
    loads = []
    original_load = PhasePredictor.load
    def recording_load(model, refs):
        loads.append((Path(model), Path(refs)))
        return original_load(model, refs)
    monkeypatch.setattr(PhasePredictor, "load", recording_load)
    win = call(MainWindow, model_dir=model_dir, refs_dir=refs_dir)
    try:
        load(win, DATA / "CoOx.json", 2)
        win._tabs.setCurrentIndex(0)
        assert win._current_region is not None
        QTest.mouseClick(win._analyze_btn, Qt.LeftButton)
        deadline = time.monotonic() + 30
        while win._worker is not None and time.monotonic() < deadline:
            QCoreApplication.processEvents()
            time.sleep(.005)
        assert win._worker is None
        assert current_table(win).rowCount() == 3
        assert "完成" in win._log.toPlainText()
        assert loads == [(model_dir, refs_dir)]
        assert call(win._get_predictor, win._current_region) is win._predictors["co2p"]
        assert len(loads) == 1
    finally:
        if win._worker is not None:
            win._worker.requestInterruption()
            win._worker.wait(30000)
            qapp.processEvents()
        win.close()


def test_worker_runs_prediction(qapp, tmp_path):
    """完整链路：训练迷你模型 → PhasePredictor → AnalysisWorker 信号。"""
    from PySide6.QtCore import QCoreApplication

    from autoxps.knowledge.library import ReferenceLibrary
    from autoxps.ml.models import RegressionCNN
    from autoxps.ml.predict import PhasePredictor
    from autoxps.ml.train import train
    from autoxps.sim.dataset import generate
    from autoxps.gui.workers import AnalysisWorker

    refs = Path(__file__).parents[1] / "data" / "references"
    h5 = call(generate, call(ReferenceLibrary.load, refs), n=48, seed=9, out_path=tmp_path / "w.h5")
    call(train, call(RegressionCNN, 701, 3), h5, epochs=2, batch_size=16, out_dir=tmp_path, seed=0)
    predictor = call(PhasePredictor.load, tmp_path, refs)

    region = call(sniff_and_import, DATA / "CoOx.json")[0]
    worker = call(AnalysisWorker, predictor, region)
    got: dict = {}
    failures: list[str] = []
    worker.finished_ok.connect(got.update)
    worker.failed.connect(failures.append)  # 不在槽里 pytest.fail：Qt 只打印槽里的异常，不会让它回到用例
    worker.start()
    try:
        assert worker.wait(60000), "后台分析线程没有在 60 秒内结束"
    finally:
        if worker.isRunning():  # 断言失败时线程还在运行：先请求停止，conftest 在拆除阶段等它结束
            worker.requestInterruption()
    QCoreApplication.processEvents()  # 信号排队投递到主线程的槽
    assert not failures, failures
    assert got
    assert len(got["fractions"]) == 3
    assert abs(sum(got["fractions"]) - 1.0) < 1e-4


def test_canvas_summary_and_theme(qapp, tmp_path, monkeypatch):
    """摘要框叠加层与主题应用（覆盖新 GUI 代码路径）。"""
    from PySide6.QtWidgets import QApplication

    from autoxps.core.model import XPSRegion
    from autoxps.gui.canvas import SpectrumCanvas
    from autoxps.gui.main_window import MainWindow
    from autoxps.gui.theme import apply_theme

    app = QApplication.instance() or QApplication([])
    call(apply_theme, app)
    canvas = call(SpectrumCanvas)
    region = call(XPSRegion,
        name="t", be=np.linspace(1, 100, 500), counts=np.abs(np.random.default_rng(0).normal(5, 1, 500))
    )
    canvas.show_region(region)
    canvas.show_summary("R² = 0.999 · 漂移 +0.22 eV")
    assert not canvas._summary_label.isHidden()
    assert "R²" in canvas._summary_label.text()
    canvas.resize(600, 400)
    call(canvas._position_summary)
    right_edge = canvas._summary_label.x() + canvas._summary_label.width()
    assert right_edge >= canvas.width() - 20  # 贴右下角

    from PySide6.QtWidgets import QMessageBox

    call(MainWindow)  # 构建即覆盖布局路径
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    win2 = call(MainWindow)
    call(win2._show_about)  # 被替换为无模态，验证帮助菜单路径


def test_main_entry_smoke(qapp, monkeypatch, tmp_path, preserved_entry_globals):
    """python -m autoxps 入口：主题+窗口+文件加载全链路（exec 立即返回）。"""
    import sys as _sys

    from PySide6.QtWidgets import QApplication

    import autoxps.__main__ as entry

    data = tmp_path / "s.csv"
    data.write_text("780.0,100\n780.1,200\n780.2,150\n", encoding="utf-8")
    loaded: list[str] = []
    import autoxps.gui.main_window as mw_mod

    monkeypatch.setattr(
        mw_mod.MainWindow, "load_file", lambda self, p: loaded.append(str(p))
    )
    monkeypatch.setattr(QApplication, "exec", lambda self=None: 0)
    monkeypatch.setattr(_sys, "argv", ["autoxps", str(data)])
    try:
        entry.main()
    except SystemExit as exc:
        assert exc.code in (0, None)
    assert loaded == [str(data)]  # 命令行文件参数确实被加载


def test_main_entry_cold_start_subprocess(tmp_path):
    """冷启动回归：全新解释器跑入口（不缓存模块），专抓导入顺序错误。"""
    import subprocess
    import sys

    data = tmp_path / "s.csv"
    data.write_text("780.0,100\n780.1,200\n780.2,150\n", encoding="utf-8")
    # 子进程跑本进程导入的那份源码（隔离变异运行器下是快照），不是可编辑安装指向的工作区。
    # 按 UTF-8、替换无法解码的字节：断言消息里的 proc.stderr[...] 不能因为解码失败变成 None。
    env = child_environment(AUTOXPS_EXIT_AFTER_SHOW="1", QT_QPA_PLATFORM="offscreen")
    import time

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "autoxps", str(data)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            cwd=Path(__file__).parents[1], env=env,
            timeout=120,
        )
    except subprocess.TimeoutExpired as expired:
        proc = None
        require(False, f"入口在 {expired.timeout:g} 秒内没有退出（例如开场画面的停留循环没有结束）")
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, proc.stderr[-800:]
    # 科学栈真实加载过（torch/lmfit/Qt 导入地板 ≥5s）——
    # __main__ 守卫被破坏时会瞬间空退，同样过不了这道闸
    assert elapsed >= 2.0


def _fake_refined(region):
    """构造与 RefineResult 同接口的精修结果（完美拟合，网格略超出实测窗口）。"""
    from types import SimpleNamespace

    grid = np.linspace(region.be.min() - 5.0, region.be.max() + 5.0, 200)
    curve = call(np.interp, grid, region.be, region.counts) / float(region.counts.max())
    return SimpleNamespace(
        grid=grid,
        model_curve=curve,
        phase_curves=[("Co3O4", curve), ("Co metal", np.zeros_like(grid))],
        fractions=np.array([1.0, 0.0]),
        shift_eV=0.0,
        sigma_eV=0.30,
        r_squared=0.99,
    )


def test_residual_curve_window_and_offset(qapp):
    """残差仅在实测能量窗口内、带下移偏置；零分量相被滤出图例。"""
    win = _window(qapp)
    region = call(sniff_and_import, DATA / "CoOx.json")[0]
    win._current_region = region
    refined = _fake_refined(region)
    scale = float(region.counts.max())

    win._view_flags["residual"] = True
    packed = call(win._residual_curve, refined, scale)
    be, y = call(getitem, packed, 0), call(getitem, packed, 1)
    assert be.min() >= region.be.min() - 1e-9
    assert be.max() <= region.be.max() + 1e-9
    assert y.max() < 0.0  # 含 0.18·scale 下移偏置，与主曲线明确分离
    # 完美拟合 → 残差带应贴着 -0.18·scale 偏置线
    assert abs(float(y.max()) + 0.18 * scale) < 0.05 * scale

    names = [call(getitem, component, 0) for component in call(win._visible_components, refined, scale)]
    assert names == ["Co3O4"]  # 零分量 Co metal 不进图例

    win._view_flags["residual"] = False
    assert call(win._residual_curve, refined, scale) is None


def test_toggle_view_redraws_analysis(qapp):
    """显示开关：raw 即时隐藏；model/residual 开关触发重画（无异常）。"""
    win = _window(qapp)
    region = call(sniff_and_import, DATA / "CoOx.json")[0]
    win._current_region = region
    win.canvas.show_region(region)
    refined = _fake_refined(region)
    win._last_analysis = {
        "phases": ["Co3O4", "Co metal"],
        "fractions": np.array([1.0, 0.0]),
        "std": np.array([0.01, 0.01]),
        "refined": refined,
    }
    call(win._on_analysis_done, win._last_analysis)  # 先完整画一次
    assert (win.width(), win.height()) == (1400, 860)  # KherveFitting 式大画布
    assert win.canvas._raw_item.opts["pen"].widthF() == pytest.approx(1.4)  # 实测曲线笔宽

    call(win._toggle_view, "raw", False)
    assert win.canvas._raw_item.isVisible() is False
    call(win._toggle_view, "model", False)
    assert win._view_flags["model"] is False
    call(win._toggle_view, "residual", True)
    assert win._view_flags["residual"] is True
    assert win._last_analysis is not None  # 重画未破坏分析状态


def test_splash_pixmap_and_message(qapp):
    """启动画面：品牌位图尺寸固定、进度消息可更新。"""
    from autoxps.gui.splash import AutoXPSSplash, build_splash_pixmap

    pix = call(build_splash_pixmap)
    assert (pix.width(), pix.height()) == (640, 400)
    splash = call(AutoXPSSplash)
    assert "启动" in splash.message()
    splash.show_message("加载科学计算栈…")
    assert splash.message() == "加载科学计算栈…"
    splash.close()


def test_theme_font_size_applied(qapp):
    """主题：应用后全局字号与设计令牌一致；字体回退链按可用性选择。"""
    from PySide6.QtWidgets import QApplication

    from autoxps.gui.theme import apply_theme

    app = QApplication.instance() or QApplication([])
    call(apply_theme, app)
    assert app.font().pointSize() == 10  # 新工作区提高字号可读性


def test_theme_tokens_pinned(qapp):
    """设计令牌：首选字体族与基准字号锁定（含子进程隔离的导入默认值）。"""
    import subprocess
    import sys

    from autoxps.gui import theme as theme_mod

    assert theme_mod.FONT_CANDIDATES[0] == "Microsoft YaHei UI"
    assert theme_mod.FONT_SIZE == 10
    code = (
        "import sys; sys.path.insert(0, 'src'); "
        "from autoxps.gui import theme; print(theme.FONT_FAMILY)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=Path(__file__).parents[1],
    )
    assert out.stdout.strip() == "Microsoft YaHei UI"  # 导入默认 = 回退链首选


def test_show_region_twice_keeps_single_raw(qapp):
    """同一画布切换区域：旧实测曲线必须被移除（只留一条）。"""
    import pyqtgraph as pg

    from autoxps.core.model import XPSRegion
    from autoxps.gui.canvas import SpectrumCanvas

    canvas = call(SpectrumCanvas)
    r1 = call(XPSRegion, name="a", be=np.linspace(770, 800, 31), counts=np.ones(31))
    r2 = call(XPSRegion, name="b", be=np.linspace(780, 810, 31), counts=np.ones(31) * 2)
    canvas.show_region(r1)
    canvas.show_region(r2)
    ax = canvas._plot.getPlotItem()
    curves = [it for it in ax.items if isinstance(it, pg.PlotDataItem)]
    assert len(curves) == 1
    _, ydata = canvas._raw_item.getData()
    assert np.allclose(ydata, 2)  # 画的是新区域


def test_default_dirs_structure(qapp):
    """内置默认目录：references/models 都挂在同一 data 目录下。"""
    from autoxps.gui import main_window as mw

    assert mw._DEFAULT_REFS.name == "references"
    assert mw._DEFAULT_MODEL.name == "co2p"
    assert mw._DEFAULT_MODEL.parent.name == "models"
    assert mw._DEFAULT_REFS.parent == mw._DEFAULT_MODEL.parent.parent  # data/


def test_vbar_states_and_toolbar_icon_size(qapp):
    """竖排开关初始态（前三个开/残差关）；两条工具栏图标尺寸。"""
    from PySide6.QtCore import QSize
    from PySide6.QtWidgets import QToolBar

    win = _window(qapp)
    toggles = [a for a in win._vbar.actions() if a.isCheckable()]
    assert [a.isChecked() for a in toggles] == [True, True, True, False, False, False]
    assert win._vbar.iconSize() == QSize(22, 22)
    main_bar = call(next, (tb for tb in win.findChildren(QToolBar) if tb.windowTitle() == "主工具栏"))
    assert main_bar.iconSize() == QSize(20, 20)


def test_tab_changed_negative_index(qapp):
    """负索引（Qt 无标签页时的 currentChanged(-1)）不得切到最后一个区域。"""
    win = _window(qapp)
    load(win, DATA / "CoOx.json", 2)
    call(win._on_tab_changed, 0)
    first = win._regions[0]
    call(win._on_tab_changed, -1)
    assert win._current_region is first


def test_redraw_restores_cleared_items(qapp):
    """重画：恢复被清空的叠加；包络与分量全关时摘要隐藏。"""
    win = _window(qapp)
    region = call(sniff_and_import, DATA / "CoOx.json")[0]
    win._current_region = region
    win.canvas.show_region(region)
    win._view_flags["residual"] = False
    win._last_analysis = {
        "phases": ["Co3O4", "Co metal"],
        "fractions": np.array([1.0, 0.0]),
        "std": np.array([0.01, 0.01]),
        "refined": _fake_refined(region),
    }
    call(win._on_analysis_done, win._last_analysis)
    assert win.canvas._analysis_items
    win.canvas.show_analysis([])
    assert not win.canvas._analysis_items
    call(win._redraw_analysis)  # 有区域+有分析 → 必须恢复叠加
    assert win.canvas._analysis_items
    assert not win.canvas._summary_label.isHidden()
    win._view_flags["model"] = False
    win._view_flags["components"] = False
    call(win._redraw_analysis)
    assert win.canvas._summary_label.isHidden()


def test_visible_components_threshold_and_scale(qapp):
    """零分量阈值（0.02·top）、退化守卫（1e-12）与 ×标度。"""
    from types import SimpleNamespace

    grid = np.linspace(0, 1, 50)
    refined = SimpleNamespace(
        grid=grid,
        model_curve=np.full(50, 0.5),
        phase_curves=[("边界相", np.full(50, 0.02))],
    )
    win = _window(qapp)
    comps = call(win._visible_components, refined, 100.0)
    assert [name for name, _, _ in comps] == ["边界相"]  # 0.02 > 0.02×0.5
    assert float(np.max(comps[0][2])) == pytest.approx(2.0)  # 0.02 × 100
    # 全零模型 → 1e-12 兜底，微幅分量（0.01）仍应可见
    zero = SimpleNamespace(
        grid=grid,
        model_curve=np.zeros(50),
        phase_curves=[("微幅", np.full(50, 0.01))],
    )
    assert [call(getitem, component, 0) for component in call(win._visible_components, zero, 1.0)] == ["微幅"]


def test_canvas_basics_margins_anchor_grid(qapp):
    """画布基础：无实测曲线时切可见性不抛错；边距/锚点/网格透明度。"""
    from autoxps.gui.canvas import SpectrumCanvas

    canvas = call(SpectrumCanvas)
    canvas.set_raw_visible(True)  # _raw_item 为 None → 安全返回
    m = canvas.layout().contentsMargins()
    assert (m.left(), m.top(), m.right(), m.bottom()) == (0, 0, 0, 0)
    assert tuple(canvas._empty_hint.anchor) == (0.5, 0.5)
    axis = canvas._plot.getPlotItem().getAxis("bottom")
    assert axis.grid == 102  # 网格透明度 0.4 × 255


def test_canvas_curve_data_fill_and_narrow(qapp):
    """叠加曲线数据索引、填充基准与窄画布最小边距。"""
    from autoxps.core.model import XPSRegion
    from autoxps.gui.canvas import SpectrumCanvas

    canvas = call(SpectrumCanvas)
    canvas.resize(700, 420)
    canvas.show_region(
        call(XPSRegion, name="t", be=np.linspace(770, 840, 71), counts=np.linspace(10, 100, 71))
    )
    grid = np.linspace(770, 840, 71)
    ys = np.linspace(1.0, 2.0, 71)
    canvas.show_analysis([("A", grid, ys)], model=(grid, ys), residual=(grid, -ys))
    env = call(next, (it for it in canvas._analysis_items if it.name() == "拟合包络"))
    res = call(next, (it for it in canvas._analysis_items if it.name() == "残差"))
    assert np.allclose(env.getData()[0], grid)  # 索引 0 = 能量轴
    assert np.allclose(res.getData()[0], grid)
    assert np.allclose(res.getData()[1], -ys)  # 索引 1 = 强度
    assert env.opts["fillLevel"] == 0.0
    # 窄画布：摘要框贴最小 4px 边距
    canvas.resize(60, 12)
    canvas.show_summary("一段明显超过画布宽度的摘要文字" * 2)
    call(canvas._position_summary)
    assert canvas._summary_label.x() == 4
    assert canvas._summary_label.y() == 4


def test_resolve_font_prefers_available(qapp, monkeypatch):
    """字体回退链：只选系统里真实存在的中文字体。"""
    from PySide6.QtGui import QFontDatabase

    from autoxps.gui import theme as theme_mod

    monkeypatch.setattr(theme_mod, "FONT_FAMILY", theme_mod.FONT_FAMILY)
    monkeypatch.setattr(
        QFontDatabase, "families", staticmethod(lambda: ["Noto Sans CJK SC"])
    )
    assert call(theme_mod.resolve_font) == "Noto Sans CJK SC"


def test_splash_asset_and_fallback(qapp, tmp_path, monkeypatch):
    """启动图：资产缺失时纯色兜底，尺寸保持 640×400。"""
    from autoxps.gui import splash as splash_mod
    from autoxps.gui.splash import build_splash_pixmap

    pix = call(build_splash_pixmap)
    assert (pix.width(), pix.height()) == (640, 400)
    assert not pix.isNull()

    monkeypatch.setattr(splash_mod, "_SPLASH_PNG", tmp_path / "missing.png")
    fallback = call(build_splash_pixmap)
    assert (fallback.width(), fallback.height()) == (640, 400)


def test_icons_match_golden_and_dispatch(qapp):
    """工具栏图标：逐类与基准快照一致（几何、笔宽、分发分支全锁定）。"""
    from PySide6.QtGui import QImage

    from autoxps.gui.main_window import _draw_icon

    golden_dir = DATA / "golden_icons"
    kinds = ("open", "export", "raw", "comp", "model", "residual", "smooth",
             "normalize", "range", "shift", "book")
    for kind in kinds:
        pix = call(_draw_icon, kind, "#1F7AE0")
        assert (pix.width(), pix.height()) == (22, 22)
        img = pix.toImage().convertToFormat(QImage.Format_ARGB32)
        golden = QImage(str(golden_dir / f"{kind}.png")).convertToFormat(
            QImage.Format_ARGB32
        )
        assert img.size() == golden.size(), f"图标 {kind} 尺寸与基准不一致"
        assert bytes(img.constBits()) == bytes(golden.constBits()), (
            f"图标 {kind} 与基准快照不一致"
        )


def test_main_window_default_dirs(qapp):
    """未显式指定时，模型/参考谱目录回落到内置默认位置。"""
    from autoxps.gui.main_window import _DEFAULT_MODEL, _DEFAULT_REFS

    win = _window(qapp)
    assert win._model_dir == _DEFAULT_MODEL
    assert win._refs_dir == _DEFAULT_REFS


def test_log_tab_guard(qapp, tmp_path):
    """切到日志页（越界索引）不崩、不清空当前区域。"""
    win = _window(qapp)
    f = tmp_path / "Co2p_test.csv"
    f.write_text("780.0,100\n780.1,200\n780.2,150\n", encoding="utf-8")
    load(win, f, 1)
    win._tabs.setCurrentIndex(1)  # 日志页：index == len(regions)
    assert win._tabs.tabText(1) == "日志"
    assert win._current_region is not None
    assert win._current_region.n_points == 3


def test_region_tab_contains_table(qapp, tmp_path):
    """区域标签页内嵌相分数表；竖排工具条图标尺寸固定。"""
    from PySide6.QtCore import QSize
    from PySide6.QtWidgets import QTableWidget

    win = _window(qapp)
    f = tmp_path / "Co2p_test.csv"
    f.write_text("780.0,100\n780.1,200\n780.2,150\n", encoding="utf-8")
    load(win, f, 1)
    page = win._tabs.widget(0)
    assert page.findChild(QTableWidget) is not None
    assert win._vbar.iconSize() == QSize(22, 22)


def test_splash_asset_pixels_and_fallback(qapp, tmp_path, monkeypatch):
    """启动图：资产缺失时纯色兜底，尺寸保持 640×400。"""
    from PySide6.QtGui import QImage, QPixmap

    from autoxps.gui import splash as splash_mod
    from autoxps.gui.splash import build_splash_pixmap

    pix = call(build_splash_pixmap)
    assert (pix.width(), pix.height()) == (640, 400)
    assert not pix.isNull()
    # 像素与资产文件一致（防路径解析退化到兜底）
    asset = QPixmap(str(splash_mod._SPLASH_PNG)).toImage().convertToFormat(
        QImage.Format_ARGB32
    )
    require(not asset.isNull(), "品牌图应能从解析出的路径读出")  # 读不出时按断言报出，不是空图取位
    assert bytes(pix.toImage().convertToFormat(QImage.Format_ARGB32).constBits()) == (
        bytes(asset.constBits())
    )

    monkeypatch.setattr(splash_mod, "_SPLASH_PNG", tmp_path / "missing.png")
    fallback = call(build_splash_pixmap)
    assert (fallback.width(), fallback.height()) == (640, 400)


def test_splash_message_colour_follows_the_pixmap_that_was_actually_built(qapp, tmp_path, monkeypatch):
    """进度字色与实际用上的底图一致：照片底图用深藏青；文件缺失或损坏（纯色兜底）用白。
    底图用临时生成的 PNG，不依赖本机的品牌资产（公开源码里没有这个文件）。"""
    from PySide6.QtGui import QColor, QImage

    from autoxps.gui import splash as splash_mod
    from autoxps.gui.splash import _MSG_ON_ART, _MSG_ON_FILL, AutoXPSSplash, build_splash_pixmap

    def colour():
        splash = call(AutoXPSSplash)
        try:
            return splash._msg_color
        finally:
            splash.close()

    art = tmp_path / "art.png"
    picture = QImage(32, 24, QImage.Format_ARGB32)
    picture.fill(QColor("#336699"))
    assert picture.save(str(art)), "应能在临时目录写出一张可读的 PNG 底图"
    monkeypatch.setattr(splash_mod, "_SPLASH_PNG", art)
    assert call(build_splash_pixmap).width() == 32  # 用的是底图
    assert call(splash_mod._uses_artwork) is True
    assert colour() == _MSG_ON_ART
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"\x89PNG\r\n\x1a\n" + b"not a png")
    monkeypatch.setattr(splash_mod, "_SPLASH_PNG", broken)
    assert call(build_splash_pixmap).width() == 640  # 纯色兜底
    assert call(splash_mod._uses_artwork) is False
    assert colour() == _MSG_ON_FILL
    monkeypatch.setattr(splash_mod, "_SPLASH_PNG", tmp_path / "missing.png")
    assert call(splash_mod._uses_artwork) is False
    assert colour() == _MSG_ON_FILL


def test_main_window_layout_constants(qapp, tmp_path):
    """布局关键常量：日志高度/边距/拉伸、表格列模式、页面边距。"""
    from PySide6.QtWidgets import QHeaderView

    win = _window(qapp)
    f = tmp_path / "Co2p_test.csv"
    f.write_text("780.0,100\n780.1,200\n780.2,150\n", encoding="utf-8")
    load(win, f, 1)

    assert win._log.maximumHeight() > 110  # 日志随可调分栏扩展
    log_page = win._log.parentWidget()
    require(log_page is not None, "日志表应放在带边距的页容器里")
    log_layout = call(call(getattr, log_page, "layout"))
    require(log_layout is not None, "日志表的页容器应有布局")
    log_m = call(call(getattr, log_layout, "contentsMargins"))
    assert (log_m.left(), log_m.top(), log_m.right(), log_m.bottom()) == (6, 6, 6, 6)
    assert not win.centralWidget().childrenCollapsible()
    assert not win._plot_splitter.childrenCollapsible()
    central = win.centralWidget().widget(1).layout()
    m = central.contentsMargins()
    assert (m.left(), m.top(), m.right(), m.bottom()) == (10, 8, 10, 8)
    assert central.spacing() == 6

    table = current_table(win)
    assert (table.rowCount(), table.columnCount()) == (0, 4)
    header = table.horizontalHeader()
    assert header.sectionResizeMode(0) == QHeaderView.Stretch
    assert header.sectionResizeMode(1) == QHeaderView.ResizeToContents
    assert header.sectionResizeMode(2) == QHeaderView.ResizeToContents
    page_m = win._tabs.widget(0).layout().contentsMargins()
    assert (page_m.left(), page_m.top(), page_m.right(), page_m.bottom()) == (6, 6, 6, 6)


def test_analysis_paths_direct_calls(qapp):
    """直达调用（绕开 Qt 信号吞异常）：守卫/默认值/标度/状态栏分支。"""
    win = _window(qapp)
    region = call(sniff_and_import, DATA / "CoOx.json")[0]
    win._current_region = region
    win.canvas.show_region(region)
    refined = _fake_refined(region)

    # 越界标签页守卫：直接调用不应异常、不应改当前区域
    call(win._on_tab_changed, 1)
    assert win._current_region is region
    # 有区域、无分析 → 重画直接返回（不得把 None 喂给 _on_analysis_done）
    call(win._redraw_analysis)
    # 标度 = 实测计数最大值
    assert call(win._display_scale) == pytest.approx(float(region.counts.max()))
    # 无区域 → 1.0
    win._current_region = None
    assert call(win._display_scale) == 1.0

    # 状态栏：已加载预测器时显示模型族
    win._current_region = region
    win._predictors = {"co2p": object()}
    call(win._update_status)
    assert "模型" in win.statusBar().currentMessage()
    win._predictors = {}

    # 导出守卫：有分析但没选区域 → 仅提示，不弹对话框、不异常
    win._last_analysis = {
        "phases": ["Co3O4"],
        "fractions": np.array([1.0]),
        "std": np.array([0.01]),
        "refined": refined,
    }
    win._current_region = None
    call(win._on_export_clicked)
    assert "先完成一次分析" in win._log.toPlainText()


def test_fill_table_dominant_emphasis_and_model_scale(qapp):
    """主相加粗+着色；模型包络按实测计数标度（max≈counts.max）。"""
    from PySide6.QtGui import QColor

    win = _window(qapp)
    region = call(sniff_and_import, DATA / "CoOx.json")[0]
    load(win, DATA / "CoOx.json", 2)  # 建立区域标签页（表挂在页上）
    win._current_region = region
    win.canvas.show_region(region)
    win._view_flags["residual"] = False
    call(win._on_analysis_done,
        {
            "phases": ["Co3O4", "Co metal"],
            "fractions": np.array([1.0, 0.0]),
            "std": np.array([0.01, 0.01]),
            "refined": _fake_refined(region),
        }
    )
    table = win._region_tables[0]
    # dominant = 0（精修后 Co3O4 = 1.0）
    assert cell(table, 0, 0).font().bold() is True
    assert cell(table, 1, 0).font().bold() is False
    assert cell(table, 0, 1).background().color() == QColor("#E8F1FC")
    assert cell(table, 1, 1).background().color() != QColor("#E8F1FC")
    # 拟合包络叠加曲线的峰值 ≈ 实测计数最大值（× 标度正确）
    model_item = [it for it in win.canvas._analysis_items if it.name() == "拟合包络"]
    assert model_item, "应绘制拟合包络"
    _, ydata = model_item[0].getData()
    assert float(np.max(ydata)) == pytest.approx(float(region.counts.max()), rel=0.05)

    # model 关、components 开 → 摘要仍显示
    call(win._toggle_view, "model", False)
    assert not win.canvas._summary_label.isHidden()


def test_canvas_analysis_pens_and_overlays(qapp):
    """画布：分量/包络/残差笔宽、摘要框与光标读数位置、图例与轴字体。"""
    from PySide6.QtCore import QPointF

    from autoxps.core.model import XPSRegion
    from autoxps.gui.canvas import SpectrumCanvas
    from autoxps.gui.theme import FONT_SIZE

    canvas = call(SpectrumCanvas)
    canvas.resize(700, 420)
    region = call(XPSRegion, name="t", be=np.linspace(770, 840, 71), counts=np.linspace(10, 100, 71))
    canvas.show_region(region)

    grid = np.linspace(770, 840, 71)
    canvas.show_analysis(
        [("A", grid, np.ones(71)), ("B", grid, np.ones(71) * 0.5)],
        model=(grid, np.ones(71)),
        residual=(grid, np.full(71, -5.0)),
    )
    pens = [item.opts["pen"].widthF() for item in canvas._analysis_items]
    assert call(getitem, pens, 0) == pytest.approx(1.6)  # 相分量
    assert call(getitem, pens, 2) == pytest.approx(1.1)  # 拟合包络
    assert call(getitem, pens, 3) == pytest.approx(1.0)  # 残差

    canvas.show_summary("R² = 0.999")
    call(canvas._position_summary)
    label = canvas._summary_label
    assert label.x() == canvas.width() - label.width() - 14  # 右下 14px 边距
    assert label.y() == canvas.height() - label.height() - 54  # 留出X轴刻度与标签

    center = QPointF(canvas._plot.sceneBoundingRect().center())
    call(canvas._on_mouse_moved, (center,))
    assert not canvas._cursor_label.isHidden()
    assert (canvas._cursor_label.x(), canvas._cursor_label.y()) == (12, 8)
    assert "BE" in canvas._cursor_label.text()
    call(canvas._on_mouse_moved, (QPointF(-9999, -9999),))  # 画布外 → 隐藏
    assert canvas._cursor_label.isHidden()

    assert canvas._cursor_proxy.rateLimit == 60
    assert tuple(canvas._legend.offset) == (10, 10)
    ax = canvas._plot.getPlotItem()
    assert ax.getAxis("bottom").style["tickFont"].pointSize() == FONT_SIZE - 1
    assert (canvas._empty_hint.pos().x(), canvas._empty_hint.pos().y()) == (0.5, 0.5)


def test_textbook_identify_panel(qapp, tmp_path):
    """化学态归属：金律审计表 + 标签页 + 日志（密网格合成 Cu2p + C1s 校准）。"""
    win = _window(qapp)
    be = np.arange(925.0, 969.5, 0.5)
    counts = 1000 * np.exp(-4 * np.log(2) * (be - 932.63) ** 2 / 1.5**2) + 10
    f = tmp_path / "Cu2p_test.csv"
    rows = [f"{b:.1f},{c:.0f}" for b, c in zip(be, counts)]
    f.write_text(chr(10).join(rows), encoding="utf-8")
    be_c = np.arange(280.0, 292.5, 0.2)
    counts_c = 800 * np.exp(-4 * np.log(2) * (be_c - 284.8) ** 2 / 1.2**2) + 8
    c1s = tmp_path / "C1s.csv"
    rows_c = [f"{b:.1f},{c:.0f}" for b, c in zip(be_c, counts_c)]
    c1s.write_text(chr(10).join(rows_c), encoding="utf-8")
    load(win, f, 1)
    load(win, c1s, 2)

    call(win._on_textbook_clicked)
    texts = [win._tabs.tabText(i) for i in range(win._tabs.count())]
    assert "元素归属" in texts
    table = call(win._identify_table)
    assert table.rowCount() == 2  # Cu2p + C1s（俄歇/Survey 不产生报告）
    assert table.item(0, 1).text().startswith("Cu")
    # 仅主峰不能排除缺测 I 的 CuI；沿用实测 z 排序并诚实标缺证据。
    assert table.item(0, 3).text() == "CuI"
    assert table.item(0, 5).text() == "证据不足"
    assert "元素 I 无可用窄扫峰" in table.item(0, 5).toolTip()
    assert "[其他候选] Cu2p_test: Cu(0)" in win._log.toPlainText()
    assert "[归属]" in win._log.toPlainText()

    win2 = _window(qapp)
    call(win2._on_textbook_clicked)
    assert "先打开数据" in win2._log.toPlainText()


def test_about_dialog_contains_authors(qapp, monkeypatch):
    """关于框含作者信息（苏州国家实验室-分析测试与仪器平台 刘嘉辉/胡云）。"""
    from PySide6.QtWidgets import QMessageBox

    captured = {}
    monkeypatch.setattr(
        QMessageBox, "information",
        lambda parent, title, text, *a, **k: captured.update(title=title, text=text) or QMessageBox.Ok,
    )
    win = _window(qapp)
    call(win._show_about)
    assert "苏州国家实验室-分析测试与仪器平台" in captured["text"]
    assert "刘嘉辉" in captured["text"] and "胡云" in captured["text"]


def test_family_of_matches_model_families():
    """区域名 → 模型族：前缀/空格/大小写变体全识别，非 2p 区域返回 None。"""
    from autoxps.ml.families import family_of as _family_of

    assert call(_family_of, "Co2p") == "co2p"
    assert call(_family_of, "P4·Cu 2p") == "cu2p"
    assert call(_family_of, "P5·Cu2p") == "cu2p"
    assert call(_family_of, "Fe 2p Scan") == "fe2p"
    assert call(_family_of, "Fe2p3") == "fe2p"  # 半谱名（2p3/2）同族
    assert call(_family_of, "Cu2p3") == "cu2p"
    for name in ("C1s", "O1s", "P4·CuLM2", "XPS Survey", "Zr3d", "Zn2p3", "Zn 2p3"):
        assert call(_family_of, name) is None, name


def test_analyze_unsupported_region_gives_visible_feedback(qapp):
    """一键分析点在非 2p 区域：状态栏+日志双通道提示，绝不静默。"""
    from autoxps.core.model import XPSRegion

    win = _window(qapp)
    win._regions.append(
        call(XPSRegion, name="P13·C1s", be=np.linspace(282.0, 296.0, 200),
                  counts=np.ones(200) * 100.0)
    )
    win._current_region = win._regions[0]
    call(win._on_analyze_clicked)
    msg = win.statusBar().currentMessage()
    assert "相定量" in msg and "化学态归属" in msg
    assert win._worker is None and win._analyze_btn.isEnabled()
    win.close()


def test_get_predictor_selects_family_and_caches(qapp):
    """按区域族加载对应 CNN 模型（Cu2p → Cu 相集），且同族缓存复用。"""
    from autoxps.core.model import XPSRegion

    win = _window(qapp)
    cu = call(XPSRegion, name="P4·Cu2p", be=np.linspace(925.0, 970.0, 100),
                   counts=np.ones(100) * 50.0)
    p1 = call(win._get_predictor, cu)
    assert p1.phases == ["Cu metal", "Cu2O", "CuO"]
    assert call(win._get_predictor, cu) is p1  # 缓存命中
    c1s = call(XPSRegion, name="C1s", be=np.linspace(282, 296, 10), counts=np.ones(10))
    raises(ValueError, win._get_predictor, c1s, match="相定量")
    win.close()


def test_silent_branches_have_statusbar_feedback(qapp):
    """审阅回归：导入失败/无数据提示不得只写日志页（状态栏必须同步）。"""
    win = _window(qapp)
    call(win._on_textbook_clicked)
    assert "先打开数据" in win.statusBar().currentMessage()
    call(win._on_export_clicked)
    assert "先完成一次分析" in win.statusBar().currentMessage()
    from autoxps.core.model import XPSRegion

    win._regions.append(call(XPSRegion, name="C1s", be=np.linspace(282, 296, 20),
                                  counts=np.ones(20)))
    win._current_region = None
    call(win._on_analyze_clicked)
    assert "先在左侧选择" in win.statusBar().currentMessage()
    win.close()


def test_usability_multifile_and_remember_dir(qapp, tmp_path, isolated_settings_file):
    """易用性：拖放批量导入 + 打开位置记忆。"""
    from autoxps.gui import main_window as mw

    def dense(p, center):
        p.write_text("\n".join(f"{be:.2f},{100 * np.exp(-((be - center) / 1.2) ** 2) + 5:.2f}"
                               for be in np.arange(center - 6, center + 6, 0.25)),
                     encoding="utf-8")

    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    dense(a, 285.0)
    dense(b, 531.0)
    call(mw._remember_dir, a)
    assert Path(call(mw._last_open_dir)) == tmp_path
    settings = call(mw._settings)
    settings.sync()
    assert Path(settings.fileName()) == isolated_settings_file
    assert isolated_settings_file.is_file()

    win = _window(qapp)
    win.load_dropped_paths([a, b])
    assert len(win._regions) == 2
    win.load_dropped_paths([tmp_path])  # 目录也走同一通道（嗅探递归）
    assert len(win._regions) == 4
    win.close()


def test_usability_drop_mime_gate(qapp):
    from PySide6.QtCore import QMimeData, QUrl

    from autoxps.gui.main_window import _has_file_urls

    m = QMimeData()
    m.setUrls([QUrl.fromLocalFile("C:/some/data.csv")])
    assert call(_has_file_urls, m)
    assert not call(_has_file_urls, QMimeData())
    assert not call(_has_file_urls, None)


def test_usability_export_name_sanitized(qapp):
    from autoxps.gui.main_window import _suggest_export_name

    assert call(_suggest_export_name, type("R", (), {"name": "P4·Cu 2p"})()) == "P4·Cu 2p_报告.xlsx"
    ugly = call(_suggest_export_name, type("R", (), {"name": r'a/b\c:*?"<>|'})())
    assert ugly == "a-b-c-------_报告.xlsx" and not set(r'\/:*?"<>|') & set(ugly)


def test_usability_identify_auto_focus_tab(qapp, tmp_path):
    """友好性：化学态归属完成后自动跳到元素归属页。"""
    win = _window(qapp)
    f = tmp_path / "C1s.csv"
    f.write_text("\n".join(f"{be:.2f},{200 * np.exp(-((be - 285.0) / 1.1) ** 2) + 5:.2f}"
                           for be in np.arange(279, 291, 0.2)), encoding="utf-8")
    load(win, f, 1)
    assert "C1s" in win._tabs.tabText(0)
    call(win._on_textbook_clicked)
    assert win._tabs.tabText(win._tabs.currentIndex()) == "元素归属"
    win.close()


def test_usability_global_excepthook_reaches_ui(qapp, preserved_entry_globals):
    """健壮性：全局异常钩子把未捕获异常转为界面反馈（打包版无 stderr 也可见）。"""
    import sys
    import weakref

    from autoxps import __main__ as entry

    win = _window(qapp)
    entry._WINDOW_REF = weakref.ref(win)
    call(entry._install_excepthook)
    try:
        sys.excepthook(ValueError, ValueError("boom"), None)
        assert "[内部错误]" in win.statusBar().currentMessage()
        assert "ValueError: boom" in win.statusBar().currentMessage()
    finally:
        win.close()


def test_dialogs_and_drop_event_covered(qapp, tmp_path, monkeypatch):
    """对话框与拖放事件全路径：多选打开、目录打开、真 QDropEvent 投放。"""
    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent
    from PySide6.QtWidgets import QFileDialog

    def dense(p, center):
        p.write_text("\n".join(f"{be:.2f},{100 * np.exp(-((be - center) / 1.2) ** 2) + 5:.2f}"
                               for be in np.arange(center - 5, center + 5, 0.5)),
                     encoding="utf-8")

    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    dense(a, 285.0)
    dense(b, 531.0)
    win = _window(qapp)

    monkeypatch.setattr(QFileDialog, "getOpenFileNames",
                        staticmethod(lambda *w, **k: ([str(a), str(b)], "")))
    win.open_file_dialog()
    assert len(win._regions) == 2

    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *w, **k: str(tmp_path)))
    call(win._open_directory_dialog)
    assert len(win._regions) == 4  # 通用目录回落（无 VGD → csv 批量）

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(a))])
    ev = QDropEvent(QPointF(10, 10), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    win.dropEvent(ev)
    assert ev.isAccepted() and len(win._regions) == 5
    win.close()


def test_identify_rows_readback_and_export_pick(qapp, tmp_path, monkeypatch):
    """归属表行回读 + 导出路径选择（整合 vs 单区域）。"""
    from PySide6.QtWidgets import QFileDialog

    win = _window(qapp)
    from autoxps.core.model import XPSRegion

    win._regions.append(call(XPSRegion, name="C1s", be=np.linspace(280, 292, 40),
                                  counts=np.exp(-((np.linspace(280, 292, 40) - 285) ** 2) * 2) * 100))
    call(win._on_textbook_clicked)
    assert win._identify is not None, "化学态归属入口应生成归属表"
    rows = call(win._identify_rows)
    assert rows and rows[0][0] == "C1s" and "C" in rows[0][1]  # 第二列为元素/区域合显

    # 无 CNN 分析但有归属也可独立导出，不能被当前相分析守卫拦住。
    win._current_region = win._regions[0]
    win._last_analysis = None
    target = tmp_path / "identify-only.xlsx"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    call(win._on_export_clicked)
    import openpyxl
    require(target.exists(), f"只有归属表也应能导出，实际没有生成文件：{target}")  # 导出失败只在状态栏提示
    wb_identify = openpyxl.load_workbook(target)
    assert "元素归属" in wb_identify.sheetnames
    assert wb_identify["元素归属"].cell(2, 1).value == "C1s"
    wb_identify.close()

    # 单区域单分析 → 单区域报告
    win._last_analysis = {"phases": ["A"], "fractions": np.array([1.0]),
                          "std": np.array([0.01]), "refined": None}
    win._analyses[id(win._current_region)] = win._last_analysis
    target = tmp_path / "r.xlsx"
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *w, **k: (str(target), "")))
    call(win._on_export_clicked)
    assert target.exists()
    import openpyxl
    wb = openpyxl.load_workbook(target)
    assert "总览" in wb.sheetnames and "元素归属" in wb.sheetnames  # 有归属 → 整合
    win.close()


def test_explicit_batch_analyzes_supported_regions(qapp):
    """分析当前只反馈不支持；分析全部显式批量处理支持的区域。"""
    from PySide6.QtCore import QObject, Signal

    from autoxps.core.model import XPSRegion

    class StubWorker(QObject):
        finished_ok = Signal(dict)
        failed = Signal(str)
        finished = Signal()
        progress = Signal(str)

        def __init__(self, predictor, region, parent=None):
            super().__init__(parent)
            self.region = region

        def start(self):
            self.finished_ok.emit({
                "phases": ["Cu2O"], "fractions": np.array([1.0]),
                "std": np.array([0.01]), "refined": None,
            })
            self.finished.emit()

    def mk(name):
        return call(XPSRegion, name=name, be=np.linspace(925, 970, 60), counts=np.ones(60) * 10)

    win = _window(qapp)
    win._regions = [mk("P13·C1s"), mk("P4·Cu2p"), mk("P6·Cu2p")]
    for r in win._regions:
        win._region_tables.append(call(win._make_table))
    win._current_region = win._regions[0]  # 停在 C1s（用户场景）

    orig_worker = __import__("autoxps.gui.main_window", fromlist=["AnalysisWorker"]).AnalysisWorker
    import autoxps.gui.main_window as mw
    mw.AnalysisWorker = StubWorker
    try:
        win._predictors["cu2p"] = object()  # 免真模型加载
        call(win._on_analyze_clicked)
        assert not win._analyses
        call(win._on_batch_clicked)
    finally:
        mw.AnalysisWorker = orig_worker

    assert set(win._analyses) == {id(win._regions[1]), id(win._regions[2])}  # C1s 不进
    assert "批量分析" in win.statusBar().currentMessage() or \
        "批量相定量结束" in win.statusBar().currentMessage()
    # 收尾自动跳到首个已分析区域并展示
    assert win._current_region.name == "P4·Cu2p"
    assert win._last_analysis is not None
    win.close()


def test_load_file_skips_junk_metadata_files(qapp, tmp_path):
    """macOS ._ 资源叉与 Office ~$ 临时文件：静默跳过不刷屏。"""
    win = _window(qapp)
    junk = tmp_path / "._data.csv"
    junk.write_text("garbage", encoding="utf-8")
    call(win.load_file, junk)
    assert win._regions == []  # 未导入也未报错刷屏
    win.close()


def test_icons_pairwise_distinct(qapp):
    """辨识度回归：任意两个图标的像素差异必须显著（22×22 全图比对）。"""
    from PySide6.QtGui import QImage

    from autoxps.gui.main_window import _draw_icon

    kinds = ("open", "export", "raw", "comp", "model", "residual", "smooth",
             "normalize", "range", "shift", "book")
    imgs = {}
    for k in kinds:
        img = call(_draw_icon, k, "#1F7AE0").toImage().convertToFormat(QImage.Format_ARGB32)
        imgs[k] = bytes(img.constBits())
    for i, a in enumerate(kinds):
        for b in kinds[i + 1:]:
            same = sum(1 for x, y in zip(imgs[a], imgs[b]) if x == y)
            ratio = same / len(imgs[a])
            assert ratio < 0.995, f"图标 {a} 与 {b} 过于相似（相同字节 {ratio:.1%}）"
