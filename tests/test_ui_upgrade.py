"""UI 升级回归：会话 / 导出 / 叠加 / 显示变换 / 手动校准。"""
from pathlib import Path

from operator import getitem

import numpy as np
import pytest
from PySide6.QtCore import Qt

from contracts import call, raises, require


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


# ---------- 会话 ----------

def test_session_roundtrip_and_validation(tmp_path):
    from autoxps.core.session import read_session, save_session

    f = tmp_path / "工作现场.axp.json"
    call(save_session, f, [r"E:\a.csv", r"E:\dir"])
    assert call(read_session, f) == [r"E:\a.csv", r"E:\dir"]

    bad = tmp_path / "bad.json"
    bad.write_text('{"format": "other"}', encoding="utf-8")
    raises(ValueError, read_session, bad, match="会话")
    garbage = tmp_path / "g.json"
    garbage.write_bytes(b"\x00\xff")
    raises(ValueError, read_session, garbage, match="会话")
    raises(ValueError, save_session, tmp_path / "空.axp.json", [], match="没有")


def test_session_gui_flow(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    win = __import__("autoxps.gui.main_window", fromlist=["MainWindow"]).MainWindow()
    # 无源保存 → 提示
    call(win._on_save_session)
    assert "没有可保存" in win.statusBar().currentMessage()
    # 载入两个 csv 后保存 → 恢复
    for name, center in (("a.csv", 285.0), ("b.csv", 531.0)):
        f = tmp_path / name
        f.write_text("\n".join(f"{be:.2f},{100 * np.exp(-((be - center) / 1.1) ** 2) + 5:.2f}"
                               for be in np.arange(center - 5, center + 5, 0.25)),
                     encoding="utf-8")
        call(win.load_file, f)
    assert len(win._regions) == 2, "两条谱都应进入工作区"
    target = tmp_path / "现场.axp.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *w, **k: (str(target), "")))
    call(win._on_save_session)
    assert target.exists()
    from autoxps.core.session import read_session
    assert len(call(read_session, target)) == 2
    # 空路径取消不炸
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *w, **k: ("", "")))
    call(win._on_save_session)
    win.close()


# ---------- 显示变换（canvas 纯函数） ----------

def test_display_transforms():
    from autoxps.core.model import XPSRegion
    from autoxps.gui.canvas import display_arrays, normalize_counts, smooth_counts

    rng = np.random.default_rng(7)
    be = np.linspace(280, 300, 401)
    clean = np.exp(-((be - 290) / 1.5) ** 2) * 100
    noisy = np.maximum(clean + 5.0 + rng.normal(0, 2.0, len(be)), 0.1)  # 钳正（模型校验拒负）
    assert call(smooth_counts, noisy).std() < noisy.std()  # 平滑降方差
    assert call(smooth_counts, np.array([1.0, 2.0])).tolist() == [1.0, 2.0]  # 短谱直通
    assert call(normalize_counts, clean).max() == pytest.approx(1.0)
    assert call(normalize_counts, np.zeros(5)).max() == 0.0  # 全零不炸

    region = call(XPSRegion, name="t", be=be, counts=noisy)
    packed = call(display_arrays, region, smooth=True, normalize=True, shift=1.5)
    be2, c2 = call(getitem, packed, 0), call(getitem, packed, 1)
    assert be2[0] == pytest.approx(be[0] + 1.5)
    assert c2.max() == pytest.approx(1.0, abs=0.01)
    # 原始数据未被改动
    assert region.counts.max() > 50
    # 平滑不改变基线水平
    assert call(smooth_counts, noisy)[:20].mean() == pytest.approx(noisy[:20].mean(), abs=0.5)


def test_overlay_and_restore(qapp):
    from autoxps.core.model import XPSRegion
    from autoxps.gui.main_window import MainWindow

    win = call(MainWindow)
    be = np.linspace(925, 970, 80)
    win._regions = [call(XPSRegion, name=f"P{i}·Cu2p", be=be,
                              counts=np.exp(-((be - 933 - i) / 2) ** 2) * 100)
                    for i in range(3)]
    win.canvas.show_overlay(win._regions)
    assert len(win.canvas._overlay_items) == 3
    win._current_region = win._regions[0]
    call(win._render_current)  # 非切页 render 保持叠加（变换共存）
    assert len(win.canvas._overlay_items) == 3
    # 显式切页才退出叠加
    win.canvas._overlay_active = False
    call(win._render_current)
    assert win.canvas._overlay_items == []
    win.close()


# ---------- 手动荷电校准 ----------

def test_manual_charge_shift_render_and_identify(qapp, tmp_path):
    from autoxps.core.model import XPSRegion
    from autoxps.gui.main_window import MainWindow

    win = call(MainWindow)
    be = np.linspace(280, 292, 121)
    win._regions = [call(XPSRegion, name="C1s", be=be,
                              counts=np.exp(-((be - 287.0) / 0.9) ** 2) * 200 + 5)]
    win._current_region = win._regions[0]
    win._manual_shift = -2.2  # 实测 287 → 校准后 284.8
    call(win._render_current)  # 不炸
    # 归属走平移副本：284.8 应命中吸附碳（原本 287 会偏）
    call(win._on_textbook_clicked)
    assert win._identify is not None, "化学态归属入口应生成归属表"
    rows = call(win._identify_rows)
    assert rows and "284.8" in rows[0][2]
    win.close()


# ---------- 导出 ----------

def test_export_png_and_csv(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    from autoxps.core.model import XPSRegion
    from autoxps.gui.main_window import MainWindow

    win = call(MainWindow)
    win._regions = [call(XPSRegion, name="P4·Cu 2p", be=np.linspace(930, 940, 50),
                              counts=np.linspace(100, 200, 50))]
    win._current_region = win._regions[0]
    call(win._render_current)

    png = tmp_path / "谱.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *w, **k: (str(png), "")))
    call(win._on_export_png)
    assert png.exists() and png.stat().st_size > 1000  # offscreen 也有像素

    csvf = tmp_path / "数据.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *w, **k: (str(csvf), "")))
    call(win._on_export_csv)
    require(csvf.is_file(), "导出的 CSV 应已写入")
    text = csvf.read_text(encoding="utf-8").splitlines()
    assert text[0] == "be_ev,counts"
    assert len(text) == 51
    win.close()


def test_dialog_handlers_all_branches(qapp, tmp_path, monkeypatch):
    """对话框 handler 全分支：打开会话（含缺失源）、校准三态、叠加三态。"""
    from PySide6.QtWidgets import QFileDialog, QInputDialog

    from autoxps.core.model import XPSRegion
    from autoxps.gui.main_window import MainWindow

    win = call(MainWindow)
    be = np.linspace(930, 940, 40)

    # 打开会话：1 个存在 + 1 个缺失
    csv = tmp_path / "x.csv"
    csv.write_text("\n".join(f"{b:.2f},{50 * np.exp(-((b - 933) / 1) ** 2) + 2:.2f}"
                             for b in np.arange(930, 936, 0.25)), encoding="utf-8")
    sess = tmp_path / "s.axp.json"
    from autoxps.core.session import save_session
    call(save_session, sess, [str(csv), str(tmp_path / "已消失.vgd")])
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        staticmethod(lambda *w, **k: (str(sess), "")))
    call(win._on_open_session)
    assert "恢复 1/2" in win.statusBar().currentMessage() and len(win._regions) == 1

    # 荷电校准：取消 / 非法 / 合法
    monkeypatch.setattr(QInputDialog, "getText",
                        staticmethod(lambda *w, **k: ("", False)))
    call(win._on_charge_shift_clicked)
    assert win._manual_shift == 0.0
    monkeypatch.setattr(QInputDialog, "getText",
                        staticmethod(lambda *w, **k: ("abc", True)))
    call(win._on_charge_shift_clicked)
    assert "数值" in win.statusBar().currentMessage()
    def _sig_safe_gettext(parent, title, label, *args, **kw):
        # 签名兼容 mock：位置参数只能是 EchoMode（抓"传错类型给第 4 参"类 bug）
        from PySide6.QtWidgets import QLineEdit
        assert not args or isinstance(args[0], QLineEdit.EchoMode),             f"getText 非法位置参数: {args!r}"
        return ("-2.2", True)

    monkeypatch.setattr(QInputDialog, "getText",
                        staticmethod(_sig_safe_gettext))
    call(win._on_charge_shift_clicked)
    assert win._manual_shift == -2.2 and "校准" in win.statusBar().currentMessage()
    shifted = call(getitem, call(win._regions_for_identify), 0)
    assert shifted.be[0] == pytest.approx(win._regions[0].be[0] - 2.2)
    assert win._regions[0].be[0] != shifted.be[0]  # 原数据未动

    # 叠加：取消 None / 空 / 命中
    win._regions.append(call(XPSRegion, name="P2·Cu2p", be=be,
                                  counts=np.exp(-((be - 934) / 1) ** 2) * 80 + 2))
    monkeypatch.setattr(win, "_pick_regions", lambda: None)
    call(win._on_overlay_clicked)
    assert win.canvas._overlay_items == []
    monkeypatch.setattr(win, "_pick_regions", lambda: [])
    call(win._on_overlay_clicked)
    assert "未勾选" in win.statusBar().currentMessage()
    monkeypatch.setattr(win, "_pick_regions", lambda: list(win._regions))
    call(win._on_overlay_clicked)
    assert len(win.canvas._overlay_items) == 2
    win.close()


def test_export_csv_with_model_column(qapp, tmp_path, monkeypatch):
    """带分析结果的当前区域导出：CSV 含 model 列。"""
    from types import SimpleNamespace

    from PySide6.QtWidgets import QFileDialog

    from autoxps.core.model import XPSRegion
    from autoxps.gui.main_window import MainWindow

    win = call(MainWindow)
    be = np.linspace(930, 940, 30)
    region = call(XPSRegion, name="P4·Cu2p", be=be, counts=np.exp(-((be - 933) / 1) ** 2) * 100 + 2)
    win._regions = [region]
    win._current_region = region
    refined = SimpleNamespace(grid=be,
                              model_curve=np.exp(-((be - 933) / 1) ** 2),
                              shift_eV=0.0, r_squared=0.99)
    win._last_analysis = {"phases": ["Cu2O"], "fractions": np.array([1.0]),
                          "std": np.array([0.01]), "refined": refined}
    win._analyses[id(region)] = win._last_analysis
    out = tmp_path / "带模型.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *w, **k: (str(out), "")))
    call(win._on_export_csv)
    require(out.is_file(), "导出的 CSV 应已写入")
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "be_ev,counts,model" and len(lines) == 31
    peak = max(lines[1:], key=lambda ln: float(ln.split(",")[1]))  # 峰位行：模型≈实测
    _, c, m = peak.split(",")
    assert float(m) == pytest.approx(float(c), rel=0.05)
    win.close()


def test_overlay_dialog_build_and_readback(qapp):
    """叠加对话框构建与勾选读取（offscreen 真实部件，不 exec）。"""
    from PySide6.QtWidgets import QListWidget

    from autoxps.core.model import XPSRegion
    from autoxps.gui.main_window import MainWindow

    win = call(MainWindow)
    be = np.linspace(930, 940, 30)
    win._regions = [call(XPSRegion, name=f"R{i}", be=be, counts=np.ones(30) * (i + 1))
                    for i in range(3)]
    win._current_region = win._regions[1]
    packed = call(win._build_overlay_dialog)
    dlg, listw = call(getitem, packed, 0), call(getitem, packed, 1)
    assert isinstance(listw, QListWidget) and listw.count() == 3
    assert call(win._checked_regions, listw) == [win._regions[1]]  # 当前区域预勾选
    listw.item(0).setCheckState(Qt.Checked)
    assert call(win._checked_regions, listw) == [win._regions[0], win._regions[1]]
    win.close()


def test_transform_edge_windows_and_fractional_peak():
    """平滑窗口奇偶自适应与 0<peak≤1 归一化的边界锁定。"""
    from scipy.signal import savgol_filter

    from autoxps.gui.canvas import normalize_counts, smooth_counts

    # n=6 < window=7 → 窗口收缩为 5（偶数长度收缩保持奇数）
    x = np.array([1.0, 2.0, 3.0, 2.5, 2.0, 1.5])
    assert call(smooth_counts, x, window=7) == pytest.approx(savgol_filter(x, 5, 2))
    # 峰值小于 1 的谱照样归一到 max=1
    frac = call(normalize_counts, np.array([0.5, 0.25]))
    assert frac.max() == pytest.approx(1.0)


def test_default_smoothing_window_is_seven_points_from_five_points_on():
    """默认窗口 7 点：5 点谱用 5 点窗平滑（不再直通），7 点谱用满 7 点窗，更长的谱仍是 7 点窗。"""
    from scipy.signal import savgol_filter

    from autoxps.gui.canvas import smooth_counts

    five = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
    np.testing.assert_allclose(call(smooth_counts, five), savgol_filter(five, 5, 2))
    seven = np.array([1.0, 2.0, 4.0, 3.0, 5.0, 2.0, 1.0])
    np.testing.assert_allclose(call(smooth_counts, seven), savgol_filter(seven, 7, 2))
    fifteen = np.array([1.0, 2.0, 4.0, 3.0, 5.0, 2.0, 1.0] * 2 + [3.0])
    np.testing.assert_allclose(call(smooth_counts, fifteen), savgol_filter(fifteen, 7, 2))


def test_display_divisor_of_an_all_zero_spectrum_is_one():
    """全零谱归一化时的显示除数是 1：实测与模型都除以 1，数值不变。"""
    from autoxps.core.model import XPSRegion
    from autoxps.gui.canvas import display_normalizer

    region = call(XPSRegion, name="flat", be=np.linspace(280, 290, 9), counts=np.zeros(9))
    assert call(display_normalizer, region, smooth=False, normalize=True) == 1.0
    assert call(display_normalizer, region, smooth=True, normalize=True) == 1.0


def test_show_region_without_a_shift_keeps_the_energy_axis(qapp):
    """不传 shift 时按原轴绘制：实测曲线的横坐标就是区域的结合能；平滑与归一化只改纵坐标。"""
    from autoxps.core.model import XPSRegion
    from autoxps.gui.canvas import SpectrumCanvas

    canvas = call(SpectrumCanvas)
    be = np.linspace(280, 300, 41)
    region = call(XPSRegion, name="t", be=be, counts=np.exp(-((be - 290) / 2) ** 2) * 100 + 1)
    canvas.show_region(region, smooth=True, normalize=True)
    data = call(call(getattr, canvas._raw_item, "getData"))
    np.testing.assert_array_equal(call(getitem, data, 0), be)
    assert np.max(call(getitem, data, 1)) == pytest.approx(1.0, abs=1e-6)
    canvas.close()


def test_overlay_state_survives_transform_but_exits_on_tab(qapp):
    """叠加态：显示变换/校准保持叠加曲线；显式切页退出叠加。"""
    from autoxps.core.model import XPSRegion
    from autoxps.gui.main_window import MainWindow

    win = call(MainWindow)
    be = np.linspace(925, 970, 50)
    win._regions = [call(XPSRegion, name=f"P{i}·Cu2p", be=be,
                              counts=np.exp(-((be - 933 - i) / 2) ** 2) * 100)
                    for i in range(4)]
    for i, r in enumerate(win._regions):
        tab = call(win._make_table)
        win._region_tables.append(tab)
        win._tabs.insertTab(i, __import__(
            "autoxps.gui.main_window", fromlist=["_table_page"])._table_page(tab),
            r.name)  # 真实加页：setCurrentIndex 才会触发 _on_tab_changed
    win._current_region = win._regions[0]
    call(win._render_current)
    win.canvas.show_overlay(win._regions)
    assert len(win.canvas._overlay_items) == 4
    # 叠加态下显示变换：叠加保持
    call(win._toggle_view, "smooth", True)
    assert len(win.canvas._overlay_items) == 4 and win.canvas._overlay_active
    # 手动校准同样保持
    win._manual_shift = -1.0
    call(win._render_current)
    assert len(win.canvas._overlay_items) == 4
    # 显式切页：退出叠加，恢复单谱
    win._tabs.setCurrentIndex(2)
    assert not win.canvas._overlay_active and win.canvas._overlay_items == []
    assert win.canvas._raw_item is not None
    win.close()


def test_overlay_transforms_consistent_in_overlay_state(qapp):
    """复核疑点②：叠加态校准/平滑，叠加曲线与主谱必须同基准。"""
    from autoxps.core.model import XPSRegion
    from autoxps.gui.main_window import MainWindow

    win = call(MainWindow)
    be = np.linspace(925, 970, 50)
    win._regions = [call(XPSRegion, name="P0·Cu2p", be=be, counts=np.ones(50) * 10)]
    win._current_region = win._regions[0]
    call(win._render_current)
    win.canvas.show_overlay(win._regions)
    win._manual_shift = -2.0
    call(win._render_current)
    overlay_be0 = float(win.canvas._overlay_items[0].xData[0])
    assert overlay_be0 == pytest.approx(923.0)
    assert win.canvas._raw_item is None  # 叠加时只画所选谱，避免重复叠一条当前谱
    win.close()


def test_new_source_preserves_results_and_isolates_calibration(qapp, tmp_path):
    """追加保留已完成结果，新样本不继承旧样本的手动校准。"""
    from autoxps.core.model import XPSRegion
    from autoxps.gui.main_window import MainWindow

    win = call(MainWindow)
    be = np.linspace(925, 970, 40)
    original = tmp_path / "Cu2p.csv"
    np.savetxt(original, np.column_stack([be, np.ones(40) * 10]), delimiter=",")
    call(win.load_file, original)
    assert len(win._regions) == 1, "导入应生成一条谱"
    first = win._regions[0]
    call(win._render_current)
    win.canvas.show_overlay(win._regions)
    win._manual_shift = -1.5
    win._analyses[id(win._regions[0])] = {"phases": ["X"], "fractions": np.array([1.0]),
                                "std": np.array([0.01]), "refined": None}
    new = tmp_path / "new.csv"
    new.write_text("\n".join(f"{b:.1f},10" for b in np.arange(280, 290, 0.2)),
                   encoding="utf-8")
    win.load_file(new)
    assert id(first) in win._analyses and win._last_analysis is None
    assert win._manual_shift == 0.0 and not win.canvas._overlay_active
    assert len(win._regions) == 2  # 新数据已导入
    win._tabs.setCurrentIndex(0)
    assert win._manual_shift == -1.5 and win._last_analysis is win._analyses[id(first)]
    win.close()
