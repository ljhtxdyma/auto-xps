"""谱图画布（pyqtgraph 封装，浅蓝+白主题）。

实测曲线与分析叠加（逐相分量 / 模型包络 / 残差）分层管理；
带十字光标坐标读数（KherveFitting 风格的交互反馈）。
"""
from __future__ import annotations

import numpy as np
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

import pyqtgraph as pg

from autoxps.core.model import XPSRegion
from autoxps.gui.theme import COLORS, FONT_FAMILY, FONT_SIZE

def smooth_counts(counts: np.ndarray, window: int = 7) -> np.ndarray:
    """Savitzky-Golay 平滑（显示层，不改动原始数据；窗口自适应短谱）。"""
    from scipy.signal import savgol_filter

    n = len(counts)
    if n < 5:
        return counts.copy()
    w = min(window, n if n % 2 == 1 else n - 1)
    if w < 5:
        return counts.copy()
    return savgol_filter(counts, w, 2)


def normalize_counts(counts: np.ndarray) -> np.ndarray:
    """最大值归一（max=1；全零谱原样返回）。"""
    peak = float(counts.max()) if len(counts) else 0.0
    return counts / peak if peak > 0 else counts.copy()


def display_normalizer(region: XPSRegion, smooth: bool, normalize: bool) -> float:
    """实测与模型共用的显示除数，平滑后归一化时使用平滑谱峰高。"""
    if not normalize:
        return 1.0
    counts = smooth_counts(region.counts) if smooth else region.counts
    peak = float(counts.max())
    return peak if peak > 0 else 1.0


def display_arrays(region: XPSRegion, smooth: bool, normalize: bool, shift: float):
    """区域 → 显示用 (BE, counts)：可选平滑、归一化与能量平移（正值右移）。"""
    counts = region.counts.astype(float, copy=True)
    if smooth:
        counts = smooth_counts(counts)
    counts /= display_normalizer(region, smooth, normalize)
    return region.be + shift, counts


_OVERLAY_QSS = (
    "color:#5B7186; background:rgba(255,255,255,215);"
    "border:1px solid #DCE6F1; border-radius:5px; padding:3px 8px;"
)


class SpectrumCanvas(QWidget):
    """原始谱 + 分析叠加绘制区。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._plot = pg.PlotWidget()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._plot)
        ax = self._plot.getPlotItem()
        ax.setLabel("bottom", "结合能 (eV)")
        ax.setLabel("left", "强度 (a.u.)")
        ax.invertX(True)  # XPS 惯例：BE 从高到低
        ax.showGrid(x=True, y=True, alpha=0.4)
        tick_font = QFont(FONT_FAMILY, FONT_SIZE - 1)
        for side in ("bottom", "left"):
            axis = ax.getAxis(side)
            axis.setPen(pg.mkPen(COLORS["border_strong"]))
            axis.setTextPen(pg.mkPen(COLORS["text_secondary"]))
            axis.setStyle(tickFont=tick_font)
        self._legend = ax.addLegend(offset=(10, 10))
        self._raw_item: pg.PlotDataItem | None = None
        self._analysis_items: list[pg.PlotDataItem] = []
        self._overlay_items: list[pg.PlotDataItem] = []
        self._overlay_active = False
        self._overlay_regions: list[XPSRegion] = []
        self._empty_hint = pg.TextItem(
            "打开或拖入 XPS 数据\n从左侧样本列表选择区域，开始分析",
            color=COLORS["text_secondary"],
            anchor=(0.5, 0.5),
        )
        self._empty_hint.setPos(0.5, 0.5)
        self._plot.setRange(xRange=(0, 1), yRange=(0, 1), padding=0)
        ax.addItem(self._empty_hint, ignoreBounds=True)

        self._build_crosshair(ax)
        self._summary_label = QLabel("", self)
        self._summary_label.setStyleSheet(_OVERLAY_QSS)
        self._summary_label.hide()

    # ---------- 十字光标 ----------

    def _build_crosshair(self, ax: pg.PlotItem) -> None:
        pen = pg.mkPen(COLORS["border_strong"], style=pg.QtCore.Qt.DashLine)
        self._vline = pg.InfiniteLine(angle=90, movable=False, pen=pen)
        self._hline = pg.InfiniteLine(angle=0, movable=False, pen=pen)
        self._vline.hide()
        self._hline.hide()
        ax.addItem(self._vline, ignoreBounds=True)
        ax.addItem(self._hline, ignoreBounds=True)
        self._cursor_label = QLabel("BE: — eV   强度: —", self)
        self._cursor_label.setStyleSheet(_OVERLAY_QSS)
        self._cursor_label.hide()
        self._cursor_proxy = pg.SignalProxy(
            self._plot.scene().sigMouseMoved, rateLimit=60, slot=self._on_mouse_moved
        )

    def _on_mouse_moved(self, event) -> None:
        pos = event[0]
        if not self._plot.sceneBoundingRect().contains(pos):
            self._set_crosshair_visible(False)
            return
        point = self._plot.getPlotItem().vb.mapSceneToView(pos)
        self._vline.setPos(point.x())
        self._hline.setPos(point.y())
        self._cursor_label.setText(f"BE: {point.x():.2f} eV   强度: {point.y():,.0f}")
        self._cursor_label.adjustSize()
        self._cursor_label.show()
        self._cursor_label.move(12, 8)
        self._set_crosshair_visible(True)

    def _set_crosshair_visible(self, visible: bool) -> None:
        self._vline.setVisible(visible)
        self._hline.setVisible(visible)
        self._cursor_label.setVisible(visible)

    # ---------- 右下角摘要 ----------

    def show_summary(self, text: str) -> None:
        """右下角拟合摘要注释框（如 R²、漂移）。"""
        self._summary_label.setText(text)
        self._summary_label.adjustSize()
        self._summary_label.show()
        self._position_summary()

    def hide_summary(self) -> None:
        """包络/分量都不显示时，摘要框一并隐藏。"""
        self._summary_label.hide()

    def _position_summary(self) -> None:
        if self._summary_label.isHidden():
            return
        size = self._summary_label.sizeHint()
        self._summary_label.move(
            max((self.width() - size.width()) - 14, 4),
            max((self.height() - size.height()) - 54, 4),
        )

    def resizeEvent(self, event) -> None:  # noqa: N802 —— Qt 命名
        super().resizeEvent(event)
        self._position_summary()

    # ---------- 数据绘制 ----------

    def show_region(
        self,
        region: XPSRegion,
        smooth: bool = False,
        normalize: bool = False,
        shift: float = 0.0,
        restore_overlay: bool = False,
    ) -> None:
        """绘制原始谱（替换旧图）；平滑/归一化/能量平移均为显示层变换。

        restore_overlay=True 时保留叠加曲线（叠加态下的开关/校准操作）。
        """
        if not restore_overlay:
            self._overlay_items and self._clear_overlay()
        self._set_crosshair_visible(False)
        self._remove_analysis_items()
        if self._raw_item is not None:
            self._plot.removeItem(self._raw_item)
            self._raw_item = None
        try:
            self._plot.removeItem(self._empty_hint)
        except ValueError:
            pass  # 已移除
        be, counts = display_arrays(region, smooth, normalize, shift)
        self._raw_item = self._plot.plot(
            be, counts, name="实测数据",
            pen=pg.mkPen(COLORS["curve_raw"], width=1.4),
        )
        self._plot.autoRange()

    def show_overlay(self, regions: list[XPSRegion], normalize: bool = True) -> None:
        """多区域叠加对比（各自配色 + 图例；归一化到 max=1 便于形状对比）。

        进入叠加态：其后 show_region(..., restore_overlay=True) 可在保持
        叠加的前提下应用显示变换；显式单区域请求（默认）退出叠加态。
        """
        self._clear_overlay()
        self._remove_analysis_items()
        if self._raw_item is not None:
            self._plot.removeItem(self._raw_item)
            self._raw_item = None
        try:
            self._plot.removeItem(self._empty_hint)
        except ValueError:
            pass
        palette = COLORS["curve_phase"] + [COLORS["curve_raw"]]
        for i, region in enumerate(regions):
            counts = normalize_counts(region.counts) if normalize else region.counts
            item = self._plot.plot(
                region.be, counts, name=region.name,
                pen=pg.mkPen(palette[i % len(palette)], width=1.5),
            )
            self._overlay_items.append(item)
        self._overlay_active = bool(regions)
        self._overlay_regions = list(regions)
        self._plot.autoRange()

    def apply_transforms_to_overlay(
        self, smooth: bool, normalize: bool, shift: float, shifts=None
    ) -> None:
        """叠加态下重新应用显示变换（平滑/归一化/荷电平移）到全部叠加谱。"""
        if not (self._overlay_active and self._overlay_regions):
            return
        for item, region in zip(self._overlay_items, self._overlay_regions):
            offset = (shifts or {}).get(id(region), shift)
            be, counts = display_arrays(region, smooth, normalize, offset)
            item.setData(be, counts)

    def _clear_overlay(self) -> None:
        for item in self._overlay_items:
            self._plot.removeItem(item)
        self._overlay_items = []
        self._overlay_active = False
        self._overlay_regions = []

    def set_raw_visible(self, visible: bool) -> None:
        """显示/隐藏实测曲线（分析叠加不受影响）。"""
        if self._raw_item is not None:
            self._raw_item.setVisible(visible)

    def show_analysis(
        self,
        components: list[tuple[str, np.ndarray, np.ndarray]],
        model: tuple[np.ndarray, np.ndarray] | None = None,
        residual: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        """叠加逐相分量 (名称, be, counts)、模型包络与残差。

        逐相曲线纯色细线（线型轮换）；包络虚线浅蓝填充；
        残差为贴近零线的灰色细线（实测−拟合）。
        """
        self._remove_analysis_items()
        palette = COLORS["curve_phase"]
        styles = [pg.QtCore.Qt.SolidLine, pg.QtCore.Qt.DashLine, pg.QtCore.Qt.DotLine]
        for i, (name, be, counts) in enumerate(components):
            color = palette[i % len(palette)]
            style = styles[i % len(styles)]
            self._add_analysis_curve(
                be, counts, name=name,
                pen=pg.mkPen(color, width=1.6, style=style),
            )
        if model is not None:
            self._add_analysis_curve(
                model[0], model[1], name="拟合包络",
                pen=pg.mkPen(COLORS["curve_raw"], width=1.1, style=pg.QtCore.Qt.DashLine),
                fill=COLORS["curve_model"],
            )
        if residual is not None:
            self._add_analysis_curve(
                residual[0], residual[1], name="残差",
                pen=pg.mkPen(COLORS["text_secondary"], width=1.0),
                fill=None,
            )
            self._plot.autoRange()  # 残差位于数据下方，需扩视野

    def _add_analysis_curve(self, x, y, name: str, pen, fill: str | None = None) -> None:
        kwargs: dict = {"pen": pen, "name": name}
        if fill is not None:
            kwargs["fillLevel"] = 0.0
            kwargs["brush"] = pg.mkBrush(fill + "30")  # ~19% alpha
        item = self._plot.plot(x, y, **kwargs)
        self._analysis_items.append(item)

    def _remove_analysis_items(self) -> None:
        for item in self._analysis_items:
            self._plot.removeItem(item)
        self._analysis_items = []
