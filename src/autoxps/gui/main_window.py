"""主窗口：学习 KherveFitting 布局的浅蓝+白现代风格。

结构：顶部图标工具栏 | 左侧竖排显示开关 | 中央谱图 | 底部区域标签页（FlatNotebook 风格）
+ 状态栏。标签页切换即切换 core level（对应 KherveFitting 的 tabbed grid）。
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSize, Qt, Slot
from PySide6.QtCore import QPoint
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QIcon,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QMenu,
    QScrollArea,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QTableWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from autoxps.core.importers import file_dialog_filter, sniff_and_import
from autoxps.core.model import XPSRegion
from autoxps.core.context import effective_shift, orbital_name, sample_key, sample_label
from autoxps.core.results import (
    aligned_refined_fractions, analysis_notes, model_counts_scale, refined_fraction_label,
)
from autoxps.gui.canvas import SpectrumCanvas, display_normalizer
from autoxps.gui.workers import AnalysisWorker
from autoxps.ml.families import MODEL_FAMILIES, SUPPORTED_FAMILIES, family_of
from autoxps.ml.predict import PhasePredictor
from autoxps.paths import data_path

_DEFAULT_REFS = data_path("references")
_DEFAULT_MODEL = data_path("models", "co2p")

# 打开对话框过滤器：VGX 为 Avantage 工程文件（选它即导入旁挂的整棵 VGD 树）
_OPEN_FILTER = file_dialog_filter()

_ORG, _APP = "AutoXPS", "GUI"
_LAST_DIR_KEY = "last_open_dir"


def _settings():
    """保留原生设置，显式文件配置用于隔离或便携运行的真实 INI 存储。"""
    from PySide6.QtCore import QSettings

    filename = os.environ.get("AUTOXPS_SETTINGS_FILE")
    if filename is None:
        return QSettings(_ORG, _APP)
    path = Path(filename)
    if not path.is_absolute():
        raise ValueError("AUTOXPS_SETTINGS_FILE 必须是绝对路径")
    settings = QSettings(str(path), QSettings.IniFormat)
    settings.setFallbacksEnabled(False)
    return settings


def _last_open_dir() -> str:
    """上次打开位置（QSettings 持久化，友好性：不重复导航）。"""
    return str(_settings().value(_LAST_DIR_KEY, ""))


def _remember_dir(path) -> None:
    parent = Path(path)
    _settings().setValue(_LAST_DIR_KEY, str(parent.parent if parent.is_file() else parent))


def _has_file_urls(mime) -> bool:
    return mime is not None and mime.hasUrls() and any(u.isLocalFile() for u in mime.urls())


def _suggest_export_name(region) -> str:
    """导出默认文件名：区域名做文件名（替换 Windows 非法字符）。"""
    safe = "".join(c if c not in '\\/:*?"<>|' else "-" for c in region.name.strip()) or "报告"
    return f"{safe}_报告.xlsx"


def _rewritten_sources_note(rewritten, log_line) -> str:
    """把保存后被改写的源文件逐条写入日志，返回状态栏附注（没有改写时为空串）。"""
    for source, saved, current in rewritten:
        log_line(f"[来源变化] {source}：保存时 SHA-256 {saved}，当前 {current}；"
                 "会话内仍是保存时的数据，需要新数据请重新导入")
    return f"；{len(rewritten)} 个源文件在保存后被改写（见日志）" if rewritten else ""


def _icon(kind: str, color: str = "#1F7AE0") -> QIcon:
    """程序化绘制工具栏图标（无外部资源依赖）。

    提供 Off（彩色）/ On（白色）两个状态位图：可勾选按钮选中时
    背景填充主题蓝、图标反白，选中态一目了然。
    """
    icon = QIcon()
    icon.addPixmap(_draw_icon(kind, color), QIcon.Normal, QIcon.Off)
    icon.addPixmap(_draw_icon(kind, "#FFFFFF"), QIcon.Normal, QIcon.On)
    return icon


def _poly(points):
    """折线 QPainterPath（图标绘制辅助）。"""
    from PySide6.QtGui import QPainterPath

    path = QPainterPath()
    path.moveTo(*points[0])
    for pt in points[1:]:
        path.lineTo(*pt)
    return path


def _draw_icon(kind: str, color: str) -> QPixmap:
    """KherveFitting 风格：实心填充体 + 深描边 + 主色青蓝点缀。

    color 作描边与主体线条；填充用 color 的浅调（GUI 层一次 alpha 合成），
    青蓝 accent 用固定 #2AA198 系（与 color 无关，保证跨主题辨识度）。
    """
    pix = QPixmap(22, 22)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    pen = p.pen()
    pen.setColor(color)
    pen.setWidth(2)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    painter = {
        "raw": _icon_raw, "comp": _icon_comp, "model": _icon_model,
        "residual": _icon_residual, "smooth": _icon_smooth,
        "normalize": _icon_normalize, "range": _icon_range,
        "shift": _icon_shift, "open": _icon_open, "export": _icon_export,
        "book": _icon_book,
    }
    fn = painter.get(kind)
    if fn is None:
        p.end()
        return pix
    fn(p, color)
    p.end()
    return pix


def _icon_open(p, color: str) -> None:
    """打开：文件夹（浅色填充实体）。"""
    p.setBrush(QColor(255, 255, 255, 230))
    p.drawRoundedRect(3, 7, 16, 11, 2, 2)
    p.setBrush(QColor(color))
    p.drawRoundedRect(3, 4, 9, 4, 1, 1)  # 翻盖


def _icon_export(p, color: str) -> None:
    """导出报告：文档体 + 青蓝外向实心箭头。"""
    p.setBrush(QColor(255, 255, 255, 230))
    p.drawRect(4, 3, 12, 9)
    p.drawLine(7, 6, 13, 6)
    p.drawLine(7, 9, 13, 9)
    accent = QColor("#2AA198")
    p.setBrush(accent)
    p.setPen(Qt.NoPen)
    p.drawPolygon([QPoint(12, 12), QPoint(12, 18), QPoint(18, 15)])


def _icon_book(p, color: str) -> None:
    """化学态归属：书页 + 青蓝对勾。"""
    p.setBrush(QColor(255, 255, 255, 230))
    p.drawRoundedRect(4, 4, 14, 15, 2, 2)
    p.drawLine(11, 4, 11, 19)
    p.drawLine(6, 8, 9, 8)
    pen = p.pen()
    pen.setColor(QColor("#2AA198"))
    pen.setWidth(3)
    p.setPen(pen)
    p.drawPath(_poly([(13, 12), (15, 14), (18, 9)]))


def _icon_raw(p, color: str) -> None:
    """实测数据：锯齿谱线（青蓝粗线）+ 数据点标记。"""
    p.drawPath(_poly([(3, 18), (6, 11), (9, 16), (12, 6), (15, 14), (19, 9)]))
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(color))
    for pt in ((6, 11), (12, 6), (15, 14)):
        p.drawEllipse(QPoint(*pt), 1, 1)


def _icon_comp(p, color: str) -> None:
    """相分量：三根实心分色竖条（多相堆叠）。"""
    p.setPen(Qt.NoPen)
    for x, c in ((4, "#2D7DD2"), (9, "#E8862E"), (14, "#22A2A0")):
        p.setBrush(QColor(c))
        p.drawRect(x, 6, 4, 13)


def _icon_model(p, color: str) -> None:
    """拟合包络：填充钟形峰（青蓝半透）+ 底线。"""
    p.setBrush(QColor("#1F7AE0"))
    p.setPen(Qt.NoPen)
    p.drawPolygon([QPoint(4, 19), QPoint(8, 7), QPoint(11, 4),
                   QPoint(14, 7), QPoint(18, 19)])
    p.setPen(QPen(QColor(color), 2))
    p.drawLine(2, 19, 20, 19)


def _icon_residual(p, color: str) -> None:
    """残差：零基线 + 上下散点（残差点列）。"""
    p.drawLine(3, 11, 19, 11)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#D9534F"))
    for pt in ((5, 8), (8, 14), (11, 9)):
        p.drawEllipse(QPoint(*pt), 1, 1)
    p.setBrush(QColor("#2AA198"))
    for pt in ((14, 13), (17, 10)):
        p.drawEllipse(QPoint(*pt), 1, 1)


def _icon_smooth(p, color: str) -> None:
    """平滑：噪声段（灰）→ 光滑段（青蓝粗）。"""
    p.drawPath(_poly([(2, 8), (4, 4), (6, 10), (8, 5), (10, 8)]))
    pen = p.pen()
    pen.setColor(QColor("#2AA198"))
    pen.setWidth(3)
    p.setPen(pen)
    p.drawPath(_poly([(11, 8), (13, 5), (15, 4), (17, 5), (20, 8)]))


def _icon_normalize(p, color: str) -> None:
    """归一化：两峰顶对齐同一青蓝顶线（实心双峰）。"""
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#9B6BD5"))
    p.drawPolygon([QPoint(4, 19), QPoint(7, 4), QPoint(10, 19)])
    p.setBrush(QColor("#2D7DD2"))
    p.drawPolygon([QPoint(12, 19), QPoint(15, 9), QPoint(18, 19)])
    p.setPen(QPen(QColor("#2AA198"), 2))
    p.drawLine(3, 3, 19, 3)  # 目标线（顶对齐）


def _icon_range(p, color: str) -> None:
    """自动量程：四角取景框（青蓝粗角）。"""
    pen = p.pen()
    pen.setColor(QColor("#2AA198"))
    pen.setWidth(3)
    p.setPen(pen)
    p.drawLine(3, 8, 3, 3)
    p.drawLine(3, 3, 8, 3)
    p.drawLine(14, 3, 19, 3)
    p.drawLine(19, 3, 19, 8)
    p.drawLine(19, 14, 19, 19)
    p.drawLine(19, 19, 14, 19)
    p.drawLine(8, 19, 3, 19)
    p.drawLine(3, 19, 3, 14)


def _icon_shift(p, color: str) -> None:
    """荷电校准：谱峰（描边）+ 青蓝实心右移箭头。"""
    p.drawArc(3, 8, 10, 10, 0, 180 * 16)
    p.drawLine(3, 18, 12, 18)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#2AA198"))
    p.drawPolygon([QPoint(12, 8), QPoint(12, 14), QPoint(19, 11)])


class MainWindow(QMainWindow):
    def __init__(self, model_dir: Path | None = None, refs_dir: Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle("AutoXPS —— XPS 自动处理分析平台")
        self.resize(1400, 860)
        self._regions: list[XPSRegion] = []
        self._current_region: XPSRegion | None = None
        self._worker: AnalysisWorker | None = None
        self._cancel_requested = False
        self._close_pending = False
        self._guide = None  # “帮助 → 使用指南”的窗口；关闭只是隐藏，主窗口只留一个
        self._predictors: dict[str, PhasePredictor] = {}  # 族 → 已加载模型（懒加载缓存）
        self._last_analysis: dict | None = None
        self._analyses: dict[int, dict] = {}  # 区域对象标识 → 结果；_regions 持有对象，允许同名谱
        self._batch_queue: list[XPSRegion] = []  # 批量相定量待处理区域
        self._batch_region: XPSRegion | None = None  # 当前批量线程对应的区域
        self._view_flags = {
            "raw": True, "components": True, "model": True,
            "residual": False, "smooth": False, "normalize": False,
        }
        self._calibrations: dict[str, float] = {}  # 样本key→手动位移；缺省自动C1s
        self._session_sources: list[str] = []  # 已加载数据源（会话保存用）
        self._model_dir = model_dir or _DEFAULT_MODEL
        self._refs_dir = refs_dir or _DEFAULT_REFS
        self._build_ui()
        self.setAcceptDrops(True)  # 文件/目录可直接拖入窗口导入
        self._update_status()

    # ---------- UI 构建 ----------

    def _build_ui(self) -> None:
        self._build_menu()
        self._build_toolbar()
        self.canvas = SpectrumCanvas()
        self._build_display_toolbar()
        self._build_workspace()

    def _build_display_toolbar(self) -> None:

        self._vbar = QToolBar("显示")
        self._vbar.setMovable(False)
        self._vbar.setIconSize(QSize(22, 22))
        self._vbar.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._view_actions = {}
        for key, kind, tip in (
            ("raw", "raw", "显示/隐藏 实测数据"),
            ("components", "comp", "显示/隐藏 相分量"),
            ("model", "model", "显示/隐藏 拟合包络"),
            ("residual", "residual", "显示/隐藏 残差（实测−拟合）"),
            ("smooth", "smooth", "显示层平滑（Savitzky-Golay，不改原始数据）"),
            ("normalize", "normalize", "显示层归一化（max=1，便于形状对比）"),
        ):
            label = {"raw": "实测", "components": "组分", "model": "模型",
                     "residual": "残差", "smooth": "平滑", "normalize": "归一化"}[key]
            action = QAction(_icon(kind), label, self)
            action.setToolTip(tip)
            action.setCheckable(True)
            action.setChecked(key in ("raw", "components", "model"))
            action.triggered.connect(lambda checked, k=key: self._toggle_view(k, checked))
            self._vbar.addAction(action)
            self._view_actions[key] = action
        self._view_flags["residual"] = False
        self._vbar.addSeparator()
        overlay_a = QAction(_icon("comp"), "叠加对比", self)
        overlay_a.setToolTip("叠加对比：多区域归一化同图（再点左侧任一区域恢复）")
        overlay_a.triggered.connect(self._on_overlay_clicked)
        self._vbar.addAction(overlay_a)
        shift_a = QAction(_icon("shift"), "荷电校准", self)
        shift_a.setToolTip("手动荷电校准：输入位移 eV（显示与化学态归属共用）")
        shift_a.triggered.connect(self._on_charge_shift_clicked)
        self._vbar.addAction(shift_a)
        self._vbar.addSeparator()
        autorange = QAction(_icon("range"), "自动量程", self)
        autorange.setToolTip("自动量程")
        autorange.triggered.connect(lambda: self.canvas._plot.autoRange())
        self._vbar.addAction(autorange)
        self.addToolBarBreak()
        self.addToolBar(Qt.TopToolBarArea, self._vbar)

    def _build_workspace(self) -> None:
        from autoxps.gui.navigation import WorkspaceNavigation

        self._tabs = QTabWidget()
        self._tabs.setMinimumHeight(190)
        self._tabs.tabBar().hide()
        self._tabs.currentChanged.connect(self._on_tab_changed)
        self._region_tables: list[QTableWidget] = []
        self._identify: QTableWidget | None = None
        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setPlaceholderText("导入、分析和导出记录将在这里显示")
        self._navigation = WorkspaceNavigation()
        self._navigation.regionSelected.connect(self._select_region)
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)
        self._region_heading = QLabel("从一份光谱开始")
        self._region_heading.setStyleSheet("font-size:18px;font-weight:600;color:#1C2B3A;")
        self._source_heading = QLabel("打开或拖入数据文件；会话可保存光谱、分析结果及显示状态。")
        self._source_heading.setWordWrap(True)
        self._source_heading.setStyleSheet("color:#5B7186;")
        layout.addWidget(self._region_heading)
        layout.addWidget(self._source_heading)
        self._plot_splitter = QSplitter(Qt.Vertical)
        self._plot_splitter.addWidget(self.canvas)
        details = QWidget()
        details_layout = QVBoxLayout(details)
        details_layout.setContentsMargins(0, 0, 0, 0)
        details_layout.addWidget(self._build_result_switcher())
        self._result_note = QLabel("选择区域后可分析；Co 2p / Cu 2p / Fe 2p 支持参考库相分数估计。")
        self._result_note.setWordWrap(True)
        self._result_note.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self._result_note.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._result_note.setStyleSheet("color:#53667A; padding:5px 8px;background:#E8F1FC;border-radius:4px;")
        self._result_notes_scroll = QScrollArea()
        self._result_notes_scroll.setAccessibleName("分析说明")
        self._result_notes_scroll.setWidgetResizable(True)
        self._result_notes_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._result_notes_scroll.setMinimumHeight(70)
        self._result_notes_scroll.setMaximumHeight(150)
        self._result_notes_scroll.setFrameShape(QScrollArea.NoFrame)
        self._result_notes_scroll.setWidget(self._result_note)
        details_layout.addWidget(self._result_notes_scroll)
        details_layout.addWidget(self._tabs, 1)
        self._plot_splitter.addWidget(details)
        self._plot_splitter.setSizes([440, 270])
        self._plot_splitter.setChildrenCollapsible(False)
        layout.addWidget(self._plot_splitter, 1)
        workspace = QSplitter(Qt.Horizontal)
        workspace.addWidget(self._navigation)
        workspace.addWidget(central)
        workspace.setSizes([280, 1120])
        workspace.setStretchFactor(1, 1)
        workspace.setChildrenCollapsible(False)
        self.setCentralWidget(workspace)
        self.setStatusBar(QStatusBar())
        self._progress = QProgressBar()
        self._progress.setFixedWidth(130)
        self._progress.setRange(0, 0)
        self._progress.hide()
        self.statusBar().addPermanentWidget(self._progress)
        self._tabs.addTab(_table_page(self._log), "日志")

    def _build_result_switcher(self) -> QWidget:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        self._section_buttons = {}
        for key, label in (("results", "相分数"), ("identify", "化学态候选"), ("log", "处理记录")):
            button = QPushButton(label)
            button.setObjectName("sectionButton")
            button.setCheckable(True)
            button.clicked.connect(lambda checked=False, k=key: self._show_section(k))
            self._section_buttons[key] = button
            layout.addWidget(button)
        layout.addStretch()
        return row

    def _show_section(self, section: str) -> None:
        if section == "identify":
            self._focus_identify_tab()
        elif section == "log":
            self._tabs.setCurrentIndex(self._tabs.count() - 1)
            # 键盘焦点跟着进入处理记录：焦点留在按钮上时，Ctrl+A、Ctrl+C 复制不到任何内容
            self._log.setFocus(Qt.OtherFocusReason)
        elif self._current_region is not None:
            index = next(i for i, region in enumerate(self._regions) if region is self._current_region)
            self._select_region(index)
        # 按钮是可勾选的：再按一次当前分区的按钮会取消它的高亮，页面并没有变；按实际显示的页对齐
        self._sync_section(self._tabs.currentIndex())

    def _select_region(self, index: int) -> None:
        if 0 <= index < len(self._regions):
            self._tabs.setCurrentIndex(index)
            self._on_tab_changed(index)  # 当前树项也可退出叠加或返回相分数

    def _sync_section(self, index: int) -> None:
        label = self._tabs.tabText(index)
        section = {"日志": "log", "元素归属": "identify"}.get(label, "results")
        for key, button in self._section_buttons.items():
            button.setChecked(key == section)
        if section == "identify":
            self._result_note.setText("以下为全部样本的化学态候选，依据峰位、俄歇参数与参考库规则；评分不是统计概率，需结合样品成分和伴峰人工复核。")
        elif section == "log":
            self._result_note.setText("处理记录保留导入、校准、分析和导出的执行反馈。")

    def _refresh_navigation(self) -> None:
        self._navigation.set_regions(self._regions, self._analyses)
        self._update_region_heading()

    def _update_region_heading(self) -> None:
        region = self._current_region
        if region is None:
            return
        index = next((i for i, item in enumerate(self._regions) if item is region), -1)
        self._navigation.set_current(index)
        self._region_heading.setText(f"{sample_label(region)}  /  {region.name}")
        mode = "手动" if sample_key(region) in self._calibrations else "自动 C1s / 无校准时保留原轴"
        self._source_heading.setText(f"{region.n_points:,} 个采样点  ·  能量校准 {self._shift_for(region):+.2f} eV（{mode}）")
        self._source_heading.setToolTip(str(region.meta.get("source_path") or region.meta.get("source", "内存光谱")))

    def _build_menu(self) -> None:
        menu = self.menuBar()
        file_menu = menu.addMenu("文件(&F)")
        open_action = QAction("打开多个文件…", self)
        open_action.setShortcut(QKeySequence("Ctrl+O"))
        open_action.triggered.connect(self.open_file_dialog)
        file_menu.addAction(open_action)
        open_dir_action = QAction("打开数据目录…", self)
        open_dir_action.setShortcut(QKeySequence("Ctrl+Shift+O"))
        open_dir_action.triggered.connect(self._open_directory_dialog)
        file_menu.addAction(open_dir_action)
        file_menu.addSeparator()
        save_session_action = QAction("保存会话…", self)
        save_session_action.setShortcut(QKeySequence("Ctrl+S"))
        save_session_action.triggered.connect(self._on_save_session)
        file_menu.addAction(save_session_action)
        open_session_action = QAction("打开会话…", self)
        open_session_action.triggered.connect(self._on_open_session)
        file_menu.addAction(open_session_action)
        file_menu.addSeparator()
        png_action = QAction("导出谱图 PNG…", self)
        png_action.triggered.connect(self._on_export_png)
        file_menu.addAction(png_action)
        csv_action = QAction("导出当前数据 CSV…", self)
        csv_action.triggered.connect(self._on_export_csv)
        file_menu.addAction(csv_action)
        quit_action = QAction("退出", self)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)
        help_menu = menu.addMenu("帮助(&H)")
        guide_action = QAction("使用指南", self)
        guide_action.setShortcut(QKeySequence("F1"))
        guide_action.triggered.connect(self._show_guide)
        help_menu.addAction(guide_action)
        about_action = QAction("关于 AutoXPS", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _build_toolbar(self) -> None:
        bar = self.addToolBar("主工具栏")
        bar.setMovable(False)
        bar.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        bar.setIconSize(QSize(20, 20))
        open_a = QAction(_icon("open"), "打开", self)
        open_a.triggered.connect(self.open_file_dialog)
        open_a.setToolTip("打开数据文件 (Ctrl+O)")
        bar.addAction(open_a)
        session = QToolButton()
        session.setText("会话")
        session.setPopupMode(QToolButton.InstantPopup)
        session_menu = QMenu(session)
        session_menu.addAction("打开会话…", self._on_open_session)
        session_menu.addAction("保存会话…", self._on_save_session)
        session.setMenu(session_menu)
        bar.addWidget(session)
        bar.addSeparator()
        self._analyze_btn = QPushButton("分析当前")
        self._analyze_btn.setObjectName("primaryBtn")
        self._analyze_btn.setCursor(Qt.PointingHandCursor)
        self._analyze_btn.setToolTip("CNN 相定量 + lmfit 精修")
        self._analyze_btn.clicked.connect(self._on_analyze_clicked)
        bar.addWidget(self._analyze_btn)
        self._batch_btn = QPushButton("分析全部")
        self._batch_btn.setToolTip("串行分析全部支持的 Co 2p / Cu 2p / Fe 2p 区域")
        self._batch_btn.clicked.connect(self._on_batch_clicked)
        bar.addWidget(self._batch_btn)
        self._cancel_btn = QPushButton("取消")
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.clicked.connect(self.cancel_analysis)
        bar.addWidget(self._cancel_btn)
        export_a = QAction(_icon("export"), "导出报告", self)
        export_a.setToolTip("导出 Excel 报告")
        export_a.triggered.connect(self._on_export_clicked)
        bar.addAction(export_a)
        book_a = QAction(_icon("book"), "化学态归属", self)
        book_a.setToolTip("教材知识库金律审计：峰位/俄歇参数/伴峰/元素一致性")
        book_a.triggered.connect(self._on_textbook_clicked)
        bar.addAction(book_a)

    # ---------- 数据加载 ----------

    @property
    def _manual_shift(self) -> float:
        if self._current_region is None:
            return 0.0
        return self._calibrations.get(sample_key(self._current_region), 0.0)

    @_manual_shift.setter
    def _manual_shift(self, value: float) -> None:
        if not np.isfinite(value):
            raise ValueError("校准位移必须为有限数值")
        if self._current_region is not None:
            self._calibrations[sample_key(self._current_region)] = float(value)

    def _shift_for(self, region) -> float:
        if region is None:
            return 0.0
        return effective_shift(region, self._regions, self._calibrations)

    def _calibration_text(self) -> str:
        if self._current_region is None:
            return ""
        key = sample_key(self._current_region)
        return str(self._calibrations[key]) if key in self._calibrations else ""

    def load_file(self, path: str | Path) -> None:
        path = Path(path)
        if path.name.startswith(("._", "~$")):
            return
        if self._worker is not None:
            self._feedback("[提示] 分析进行中，请等待完成或先取消，再导入数据")
            return
        self.statusBar().showMessage(f"[导入中] {path.name} …")
        try:
            regions = sniff_and_import(path)
            if not regions:
                raise ValueError("未读取到有效光谱")
        except (ValueError, OSError) as exc:
            self._import_failed(path, exc)
            return
        except Exception as exc:
            self._internal_error("导入失败", exc)
            return
        from autoxps.gui.workspace import append_regions, import_report_lines, import_summary

        append_regions(self, regions, str(path.resolve()))
        self._update_status()
        for line in import_report_lines(regions):
            self._log_line(line)
        self._feedback(f"[导入] {path.name}: {import_summary(regions)}；已有分析结果保留")

    def _import_failed(self, path, exc) -> None:
        from autoxps.gui.workspace import import_report_lines, import_summary

        report = getattr(exc, "report", None)
        detail = str(exc)
        if report is not None:
            for line in import_report_lines(report):
                self._log_line(line)
            summary = import_summary(report)
            if summary not in detail:
                detail += "；" + summary
        self._feedback(f"[导入失败] {path.name}: {detail}")

    def _internal_error(self, action, exc) -> None:
        import traceback

        self._log_line(traceback.format_exc())
        self._feedback(f"[内部错误] [{action}] {type(exc).__name__}: {exc}")

    def _make_table(self) -> QTableWidget:
        table = QTableWidget(0, 4)
        table.setHorizontalHeaderLabels(["相", "CNN 分数", "CNN 采样标准差 (±)", "精修分数"])
        table.verticalHeader().setVisible(False)
        table.setAlternatingRowColors(True)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        header = table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        return table

    def current_table(self) -> QTableWidget | None:
        idx = self._tabs.currentIndex()
        if 0 <= idx < len(self._region_tables):
            return self._region_tables[idx]
        return None

    def open_file_dialog(self) -> None:
        """多选打开：一次拖入整批数据文件；记忆上次目录。"""
        paths, _ = QFileDialog.getOpenFileNames(
            self, "打开 XPS 数据（可多选）", _last_open_dir(), _OPEN_FILTER
        )
        if paths:
            _remember_dir(paths[0])
            for p in paths:
                self.load_file(p)

    def _open_directory_dialog(self) -> None:
        """打开目录：整树导入（Thermo VGD 工程/PHI spe 批量）。"""
        d = QFileDialog.getExistingDirectory(self, "打开数据目录", _last_open_dir())
        if d:
            _remember_dir(d)
            self.load_file(d)

    # ---------- 会话 / 导出 / 显示工具 ----------

    def _on_save_session(self) -> None:
        if not self._regions:
            self._feedback("[提示] 当前没有可保存的数据源")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "保存会话", _last_open_dir() or "", "AutoXPS 会话 (*.axp.json)")
        if not path:
            return
        from autoxps.core.session import save_workspace
        from autoxps.gui.workspace import snapshot_state

        try:
            out = save_workspace(path, self._regions, self._analyses,
                                 self._session_sources, snapshot_state(self))
        except Exception as exc:
            self._feedback(f"[保存失败] {exc}")
            return
        self._feedback(f"[会话] 已保存 {len(self._regions)} 条光谱及 {len(self._analyses)} 份结果 → {out}")

    def _on_open_session(self) -> None:
        if self._worker is not None:
            self._feedback("[提示] 分析进行中，请等待完成或先取消，再打开会话")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "打开会话", _last_open_dir() or "", "AutoXPS 会话 (*.axp.json)")
        if not path:
            return
        loaded = self._restore_session(path)
        if loaded is None:
            return
        data, note, rewritten = loaded
        for line in data.get("import_details", []):
            self._log_line(line)
        note += _rewritten_sources_note(rewritten, self._log_line)
        self._feedback(f"[会话] {note}")

    def _restore_session(self, path: str) -> tuple[dict, str, list] | None:
        """读取、校验并恢复会话文件；失败时已给出提示并返回 None。"""
        from autoxps.core.provenance import changed_sources
        from autoxps.core.session import read_workspace
        from autoxps.gui.workspace import load_legacy, restore_workspace

        try:
            data = read_workspace(path)
            # 旧版会话重新读文件，不存在"保存后被改写"；完整会话内的数据仍是保存时的内容。
            rewritten = [] if data["legacy"] else changed_sources(data["regions"])
            if data["legacy"]:
                data, note = load_legacy(data["sources"])
            else:
                note = "已恢复嵌入的光谱、结果和显示状态（无需原始文件）"
            restore_workspace(self, data)
        except (ValueError, OSError) as exc:
            self._feedback(f"[提示] {exc}")
            return None
        except Exception as exc:
            self._internal_error("提示", exc)
            return None
        return data, note, rewritten

    def _on_export_png(self) -> None:
        if self._current_region is None:
            self._feedback("[提示] 先选择一个区域再导出谱图")
            return
        default = _suggest_export_name(self._current_region).replace("_报告.xlsx", ".png")
        path, _ = QFileDialog.getSaveFileName(self, "导出谱图 PNG", default, "PNG (*.png)")
        if not path:
            return
        if self.canvas.grab().save(path):
            self._log_line(f"[导出] 谱图 → {path}")
        else:
            self._feedback("[导出失败] PNG 保存失败")

    def _on_export_csv(self) -> None:
        region = self._current_region
        if region is None:
            self._feedback("[提示] 先选择一个区域再导出数据")
            return
        default = _suggest_export_name(region).replace("_报告.xlsx", ".csv")
        path, _ = QFileDialog.getSaveFileName(self, "导出数据 CSV", default, "CSV (*.csv)")
        if not path:
            return
        be = region.be + self._shift_for(region)
        counts = region.counts
        header = "be_ev,counts"
        refined = (self._last_analysis or {}).get("refined")
        if (refined is not None and self._last_analysis is not None
                and id(region) in self._analyses):
            # 校准仅平移输出坐标；模型应在原采样点插值，与 counts 保持配对。
            model = np.interp(region.be, refined.grid,
                              np.asarray(refined.model_curve) * model_counts_scale(region, refined))
            np.savetxt(path, np.column_stack([be, counts, model]),
                       delimiter=",", header="be_ev,counts,model", comments="")
        else:
            np.savetxt(path, np.column_stack([be, counts]),
                       delimiter=",", header=header, comments="")
        self._log_line(f"[导出] 数据 → {path}")

    def _on_overlay_clicked(self) -> None:
        """叠加对比：勾选多个区域，归一化同图（形状/峰位对比）。"""
        if not self._regions:
            self._feedback("[提示] 先打开数据再叠加对比")
            return
        picked = self._pick_regions()
        if picked is None:
            return  # 取消
        if not picked:
            self._feedback("[提示] 未勾选任何区域")
            return
        self._view_flags["normalize"] = True
        self._view_actions["normalize"].setChecked(True)
        self.canvas.show_overlay(picked, normalize=True)
        self.canvas.hide_summary()
        self._render_current()
        self._log_line(f"[叠加] {len(picked)} 个区域（归一化，点左侧任一区域恢复）")

    def _pick_regions(self):
        """弹出多选对话框 → 区域列表（取消返回 None）。"""
        dlg, listw = self._build_overlay_dialog()
        if dlg.exec() != QDialog.Accepted:
            return None
        return self._checked_regions(listw)

    def _build_overlay_dialog(self):
        """构建叠加多选对话框（当前区域默认勾选）。"""
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QListWidget

        dlg = QDialog(self)
        dlg.setWindowTitle("叠加对比（可多选）")
        layout = QVBoxLayout(dlg)
        listw = self._fill_overlay_list(QListWidget())
        layout.addWidget(listw)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)
        return dlg, listw

    def _fill_overlay_list(self, listw):
        """区域清单填入多选列表（当前区域预勾选）。"""
        from PySide6.QtWidgets import QListWidgetItem

        for r in self._regions:
            item = QListWidgetItem(f"{sample_label(r)} · {r.name}")
            item.setToolTip(str(r.meta.get("source_path") or r.meta.get("source", "")))
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if r is self._current_region else Qt.Unchecked)
            listw.addItem(item)
        return listw

    def _checked_regions(self, listw):
        """读取勾选 → 区域列表。"""
        return [self._regions[i] for i in range(listw.count())
                if listw.item(i).checkState() == Qt.Checked]

    def _on_charge_shift_clicked(self) -> None:
        """手动荷电校准：输入位移 eV（正=谱右移）；显示与化学态归属共用。"""
        from PySide6.QtWidgets import QInputDialog

        text, ok = QInputDialog.getText(
            self, "手动荷电校准",
            f"当前样本位移 eV（手动 {self._manual_shift:+.2f}；留空恢复自动 C1s，0 保留原轴）:",
            text=self._calibration_text())
        if not ok:
            return
        try:
            value = float(text or 0.0)
            if not np.isfinite(value):
                raise ValueError("非有限位移")
        except ValueError:
            self._feedback("[提示] 位移必须是数值（如 1.5 或 -2.3）")
            return
        self._manual_shift = value
        if not text.strip() and self._current_region is not None:
            self._calibrations.pop(sample_key(self._current_region), None)
        from autoxps.gui.workspace import clear_identification

        clear_identification(self)
        self._render_current()
        self._update_region_heading()
        self._feedback(f"[校准] 当前样本有效位移 {self._shift_for(self._current_region):+.2f} eV 已应用（显示、归属与导出）")

    # ---------- 拖放导入 ----------

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if _has_file_urls(event.mimeData()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802（Qt 命名）
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            event.acceptProposedAction()
            self.load_dropped_paths(paths)

    def load_dropped_paths(self, paths) -> None:
        """拖放进来的文件/目录逐个导入（与打开按钮同一通道与反馈）。"""
        for p in paths:
            self.load_file(p)

    # ---------- 区域切换（标签页） ----------

    def _on_tab_changed(self, index: int) -> None:
        self._sync_section(index)
        if index < 0 or index >= len(self._regions):
            return  # 日志/相分数页
        region = self._regions[index]
        self._current_region = region
        self._last_analysis = self._analyses.get(id(region))
        self._update_region_heading()
        # 显式切页 = 退出叠加态（叠加仅经『叠加对比』按钮进入）
        self.canvas._overlay_active = False
        self.canvas.hide_summary()
        self._result_note.setText("当前区域尚未分析。点击分析，或使用化学态归属查看候选。")
        self._render_current()
        self._log_line(f"[显示] {region.name}（{region.n_points} 点）")
        self._update_status()

    def _toggle_view(self, key: str, checked: bool) -> None:
        self._view_flags[key] = checked
        if key == "raw":
            self.canvas.set_raw_visible(checked)
            return
        if key in ("smooth", "normalize"):
            self._render_current()
            return
        self._redraw_analysis()

    def _render_current(self) -> None:
        if self._current_region is None:
            return
        if self.canvas._overlay_active:
            self.canvas.hide_summary()
            self.canvas.apply_transforms_to_overlay(
                self._view_flags["smooth"], self._view_flags["normalize"], 0.0,
                shifts={id(r): self._shift_for(r) for r in self.canvas._overlay_regions})
            return
        self.canvas.show_region(
            self._current_region, smooth=self._view_flags["smooth"],
            normalize=self._view_flags["normalize"], shift=self._shift_for(self._current_region))
        self.canvas.set_raw_visible(self._view_flags["raw"])
        if self._last_analysis is not None:
            self._redraw_analysis()

    def _redraw_analysis(self) -> None:
        """重画当前结果；显示操作不得登记结果或推进后台分析队列。"""
        if self._current_region is None or self._last_analysis is None or self.canvas._overlay_active:
            return
        self._display_analysis(self._last_analysis)

    # ---------- 分析 ----------

    def _on_analyze_clicked(self) -> None:
        region = self._current_region
        if region is None:
            self._feedback("[提示] 先在左侧选择一个区域")
            return
        if self._worker is not None:
            self._feedback("[提示] 分析进行中，请稍候")
            return
        if family_of(orbital_name(region)) is None:
            self._handle_unsupported_region(region)
            return
        try:
            predictor = self._get_predictor(region)
        except Exception as exc:  # noqa: BLE001
            self._feedback(f"[提示] {region.name}：{exc}")
            return
        self._start_worker(predictor, region)

    def _handle_unsupported_region(self, region) -> None:
        self._feedback(f"[提示] {region.name} 无相定量模型；目前支持 {SUPPORTED_FAMILIES}。"
                       "可用『化学态归属』查看候选，或点击『分析全部』处理其他支持区域。")

    def _on_batch_clicked(self) -> None:
        """显式请求批量任务，只排入模型支持的区域。"""
        if self._worker is not None:
            self._feedback("[提示] 分析进行中，请稍候")
            return
        supported = [r for r in self._regions if family_of(orbital_name(r))]
        if not supported:
            self._feedback(f"[提示] 没有支持的分析区域（{SUPPORTED_FAMILIES}），可使用化学态归属查看候选")
            return
        self._batch_queue = list(supported)
        self._run_next_batch()

    def _set_busy(self, busy: bool) -> None:
        self._analyze_btn.setEnabled(not busy)
        self._batch_btn.setEnabled(not busy)
        self._cancel_btn.setEnabled(busy)
        self._progress.setVisible(busy)

    def _start_worker(self, predictor, region) -> None:
        """启动单区域分析；来源由 worker 随结果返回。"""
        self._batch_region = None
        self._feedback(f"[分析中] {region.name} —— CNN 推理 + lmfit 精修…")
        self._launch_worker(predictor, region)

    def _launch_worker(self, predictor, region) -> None:
        """统一线程生命周期；下一任务只在 finished 信号后启动。"""
        self._set_busy(True)
        self._cancel_requested = False
        self._worker = AnalysisWorker(predictor, region, parent=self)
        self._worker.finished_ok.connect(self._on_analysis_done)
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.finished.connect(self._on_analysis_finished)
        self._worker.progress.connect(self._on_analysis_progress)
        self._worker.start()

    def _run_next_batch(self) -> None:
        """逐区域串行分析；失败跳过，成功结果不受当前选区影响。"""
        while self._batch_queue:
            region = self._batch_queue.pop(0)
            try:
                predictor = self._get_predictor(region)
            except Exception as exc:  # noqa: BLE001
                self._feedback(f"[跳过] {region.name}: {exc}")
                continue
            self._batch_region = region
            self._feedback(f"[批量分析中] {region.name}（剩 {len(self._batch_queue)} 个排队）")
            self._launch_worker(predictor, region)
            return
        self._finish_batch()

    def _finish_batch(self) -> None:
        self._batch_region = None
        self._set_busy(False)
        first_index = next((i for i, r in enumerate(self._regions)
                            if id(r) in self._analyses), None)
        if first_index is not None:
            first = self._regions[first_index]
            self._tabs.setCurrentIndex(first_index)
            self._current_region = first
            self._last_analysis = self._analyses[id(first)]
            self._display_analysis(self._last_analysis)
        self._feedback(f"[完成] 批量相定量结束：{len(self._analyses)} 个区域，可导出整合报告")

    @Slot(str)
    def _on_worker_failed(self, message: str) -> None:
        self._feedback(f"[错误] {message}")

    @Slot(str)
    def _on_analysis_progress(self, message: str) -> None:
        if not self._cancel_requested:
            self._feedback(message)

    def _feedback(self, message: str) -> None:
        """用户可见反馈：日志页 + 状态栏双通道（点按钮必须有看得见的响应）。"""
        self._log_line(message)
        self.statusBar().showMessage(message)

    @Slot()
    def _on_analysis_finished(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.deleteLater()
        self._set_busy(False)
        if self._close_pending:
            self.close()
        elif self._cancel_requested:
            self._cancel_requested = False
            self._feedback("[取消] 分析已停止，已完成的结果保留")
        elif self._batch_region is not None:
            self._run_next_batch()

    def cancel_analysis(self) -> None:
        if self._worker is None:
            return
        self._cancel_requested = True
        self._cancel_btn.setEnabled(False)
        self._batch_queue.clear()
        self._batch_region = None
        self._worker.requestInterruption()
        self._feedback("[取消中] 当前计算阶段结束后停止…")

    def closeEvent(self, event) -> None:
        if self._worker is not None:
            self._close_pending = True
            self.cancel_analysis()
            event.ignore()
            return
        event.accept()

    def _get_predictor(self, region: XPSRegion) -> PhasePredictor:
        """按区域族选择并缓存 CNN 模型（Co2p/Cu2p/Fe2p 三套）。"""
        family = family_of(orbital_name(region))
        if family is None:
            raise ValueError(
                f"相定量（判断化学物相的比例）目前支持 {SUPPORTED_FAMILIES}，"
                "可用『化学态归属』做化学态判定"
            )
        if family not in self._predictors:
            model_dir, refs_dir = ((self._model_dir, self._refs_dir) if family == "co2p"
                                   else MODEL_FAMILIES[family])
            self._predictors[family] = PhasePredictor.load(model_dir, refs_dir)
        return self._predictors[family]

    @Slot(dict)
    def _on_analysis_done(self, result: dict) -> None:
        if self._cancel_requested:
            return
        region = result.pop("_source_region", None)
        if region is None:  # 同步调用（会话恢复、预览和旧调用接口）
            region = self._batch_region or self._current_region
        if region is not None:
            self._analyses[id(region)] = result
        self._refresh_navigation()
        if region is not self._current_region:
            self._feedback(f"[分析] {region.name} 完成，结果已登记（切到该页可查看）")
            return
        self._last_analysis = result
        self._display_analysis(result)
        self._log_line(f"[分析] 完成：{region.name if region else '当前区域'}，CNN 与精修结果分列显示")

    def _display_analysis(self, result: dict) -> None:
        phases = result["phases"]
        refined = result.get("refined")
        if refined is not None:
            self._show_refined_plot(phases, refined)
        else:
            self.canvas.show_analysis([])
            self.canvas.hide_summary()
        final = aligned_refined_fractions(result)
        self._fill_table(phases, result["fractions"], result["std"], final)
        table = self.current_table()
        if table is not None:
            table.horizontalHeaderItem(3).setText(refined_fraction_label(refined))
        self._result_note.setText(analysis_notes(result))
        self._sync_section_note()
        self._update_status()

    def _sync_section_note(self) -> None:
        if self._tabs.currentIndex() >= len(self._regions):
            self._sync_section(self._tabs.currentIndex())

    def _fill_table(self, phases, fractions, std, refined_fractions=None) -> None:
        table = self.current_table()
        if table is None:
            return
        table.setRowCount(len(phases))
        final = fractions if refined_fractions is None else refined_fractions
        dominant = int(np.argmax(final))
        for i, phase in enumerate(phases):
            refined_text = "—" if refined_fractions is None else f"{refined_fractions[i]:.2f}"
            values = [phase, f"{fractions[i]:.2f}", f"±{std[i]:.2f}", refined_text]
            self._fill_phase_row(table, i, values, i == dominant)

    def _fill_phase_row(self, table, row, values, dominant: bool) -> None:
        from PySide6.QtGui import QBrush

        for col, value in enumerate(values):
            item = _text_item(value)
            if col:
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            if dominant:
                font = QFont()
                font.setBold(True)
                item.setFont(font)
                item.setBackground(QBrush(QColor("#E8F1FC")))
            table.setItem(row, col, item)

    def _show_refined_plot(self, phases, refined) -> None:
        if self.canvas._overlay_active:
            return
        scale = self._display_scale(refined)
        components = self._visible_components(refined, scale)
        model = (refined.grid + self._shift_for(self._current_region), refined.model_curve * scale)
        residual = self._residual_curve(refined, scale)
        self.canvas.show_analysis(
            components if self._view_flags["components"] else [],
            model=model if self._view_flags["model"] else None,
            residual=residual,
        )
        if self._view_flags["model"] or self._view_flags["components"]:
            self.canvas.show_summary(
                f"lmfit 精修 · 漂移 {refined.shift_eV:+.2f} eV · "
                f"附加展宽 FWHM {refined.sigma_eV:.2f} eV · R² = {refined.r_squared:.3f}"
            )
        else:
            self.canvas.hide_summary()

    def _visible_components(self, refined, scale: float):
        """幅度可感知的相分量（零分量相不进图例）。"""
        top = max(float(refined.model_curve.max()), 1e-12)
        return [
            (name, refined.grid + self._shift_for(self._current_region), curve * scale)
            for name, curve in (refined.phase_curves or [])
            if float(np.max(curve)) > 0.02 * top
        ]

    def _residual_curve(self, refined, scale: float):
        """实测−拟合 残差，仅取实测能量窗口内的网格点。

        向下平移一段偏置，使残差带与实测曲线明确分离（CasaXPS 惯例）。
        """
        if not self._view_flags["residual"] or self._current_region is None:
            return None
        region = self._current_region
        mask = (refined.grid >= region.be.min()) & (refined.grid <= region.be.max())
        if not mask.any():
            return None
        raw_on_grid = np.interp(refined.grid, region.be, region.counts)
        raw_scale = self._display_divisor()
        diff = raw_on_grid[mask] / raw_scale - refined.model_curve[mask] * scale
        return (refined.grid[mask] + self._shift_for(region), diff - 0.18 * scale)

    # ---------- 教材知识库化学态归属 ----------

    def _on_textbook_clicked(self) -> None:
        """全区域金律审计：C1s 校准 → 峰位/俄歇/伴峰/元素一致性打分。"""
        if not self._regions:
            self._feedback("[提示] 先打开数据再进行化学态归属")
            return
        from autoxps.identify.engine import identify_all

        kb = self._load_textbook_kb()
        if kb is None:
            return  # 已在 _load_textbook_kb 给出可见反馈
        reports = identify_all(self._regions, kb, manual_shifts=self._calibrations)
        if not reports:
            self._feedback("[提示] 未找到可归属的元素区域")
            return
        line = _calibration_log_line(reports)
        if line:
            self._log_line(line)
        self._fill_identify_table(reports)
        self._log_identify_reports(reports)
        self._focus_identify_tab()  # 结果就在眼前，不用在几十个区域页里找

    def _load_textbook_kb(self):
        """加载教材知识库；缺失或损坏时给出可见反馈并返回 None。

        公开源码分发不含私有知识库：此入口必须明确告知，而不是让
        FileNotFoundError 在 Qt 槽内静默消失（用户视角为"点了没反应"）。
        """
        from autoxps.knowledge.textbook import DEFAULT_KB, TextbookKB

        try:
            return TextbookKB.load()
        except FileNotFoundError:
            self._feedback(
                "[不可用] 化学态归属需要教材知识库文件，当前安装未包含："
                f"{DEFAULT_KB.name}。数据导入、CNN/精修、会话与报告不受影响。"
            )
            return None
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            self._feedback(f"[不可用] 教材知识库无法解析（{DEFAULT_KB.name}）：{exc}")
            return None

    def _focus_identify_tab(self) -> None:
        """自动跳到元素归属页（懒建表已保证存在）。"""
        self._identify_table()
        for i in range(self._tabs.count()):
            if self._tabs.tabText(i) == "元素归属":
                self._tabs.setCurrentIndex(i)
                return

    def _log_identify_reports(self, reports) -> None:
        for rep in reports:
            best = rep.best
            if best is not None:
                self._log_line(
                    f"[归属] {rep.region}: {best.state}（z={best.z_total:.2f} {best.verdict}）"
                )
            elif rep.be_measured is not None:
                self._log_line(
                    f"[归属] {rep.region}: 主峰 {rep.be_measured:.2f} eV 无匹配化学态"
                )
            self._log_identify_alternatives(rep, best)

    def _log_identify_alternatives(self, report, best) -> None:
        for candidate in report.assignments:
            if candidate is not best:
                self._log_line(
                    f"[其他候选] {report.region}: {candidate.state}"
                    f"（z={candidate.z_total:.2f} {candidate.verdict}）"
                )

    def _regions_for_identify(self):
        """已校准副本，用于查看坐标；归属引擎接收原谱与显式样本校准。"""
        return [XPSRegion(name=r.name, be=r.be + self._shift_for(r), counts=r.counts,
                          meta=dict(r.meta)) for r in self._regions]

    def _fill_identify_table(self, reports) -> None:
        table = self._identify_table()
        table.setRowCount(0)
        for rep in reports:
            if rep.be_measured is None:
                continue
            row = table.rowCount()
            table.insertRow(row)
            for col, text in enumerate(_identify_row_values(rep)):
                item = _identify_cell(text, col)
                if col in (2, 4):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                table.setItem(row, col, item)

    def _export_workbook(self, path) -> tuple:
        """多区域/有归属 → 整合报告；否则单区域报告。返回 (路径, 摘要)。"""
        from autoxps.report.xlsx import export_integrated_report, export_report

        analyses = [
            (r, self._analyses[id(r)]) for r in self._regions if id(r) in self._analyses
        ]
        id_rows = self._identify_rows() if self._identify is not None else None
        if len(analyses) > 1 or id_rows:
            out = export_integrated_report(path, analyses, id_rows,
                                           energy_shifts={id(r): self._shift_for(r) for r, _ in analyses})
            summary = ((f"整合报告（{len(analyses)} 个已分析区域"
                       + (" + 元素归属" if id_rows else "")) + "）")
        else:
            region, result = analyses[0]
            out = export_report(
                path,
                region,
                _cnn_view(result),
                result.get("refined"),
                energy_shift=self._shift_for(region),
            )
            summary = "单区域报告"
        return out, summary

    def _identify_rows(self) -> list[tuple]:
        """元素归属表当前内容 → 行元组（区域/元素/实测BE/top态/z/判定）。"""
        table = self._identify
        rows = []
        for r in range(table.rowCount()):
            vals = [table.item(r, c) for c in range(table.columnCount())]
            if any(v is not None for v in vals):
                rows.append(tuple(_identify_value(v) for v in vals))
        return rows

    def _identify_table(self) -> QTableWidget:
        """元素归属结果表（懒创建，插在日志页之前）。"""
        if self._identify is None:
            self._identify = QTableWidget(0, 6)
            self._identify.setHorizontalHeaderLabels(
                ["来源 / 区域", "元素/轨道", "主峰 BE (eV)", "首选候选态", "z 评分", "规则判定"]
            )
            self._identify.verticalHeader().setVisible(False)
            self._identify.setAlternatingRowColors(True)
            self._identify.setEditTriggers(QTableWidget.NoEditTriggers)
            header = self._identify.horizontalHeader()
            header.setSectionResizeMode(3, QHeaderView.Stretch)
            header.setSectionResizeMode(0, QHeaderView.Interactive)
            self._identify.setColumnWidth(0, 210)
            for col in (1, 2, 4, 5):
                header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
            self._tabs.insertTab(
                self._tabs.count() - 1, _table_page(self._identify), "元素归属"
            )
        return self._identify

    def _display_scale(self, refined=None) -> float:
        """归一化模型（max=1）→ 实测计数标度。"""
        if self._current_region is None:
            return 1.0
        scale = model_counts_scale(self._current_region, refined)
        return scale / self._display_divisor()

    def _display_divisor(self) -> float:
        return display_normalizer(self._current_region, self._view_flags["smooth"],
                                  self._view_flags["normalize"])

    def _update_status(self) -> None:
        parts = []
        if self._regions:
            parts.append(f"区域 {len(self._regions)} 个")
        if self._current_region is not None:
            parts.append(f"当前 {self._current_region.name}")
        if self._predictors:
            parts.append("模型 " + "/".join(sorted(self._predictors)))
        self.statusBar().showMessage("  |  ".join(parts) if parts else "就绪")

    def _log_line(self, message: str) -> None:
        import datetime as _dt

        stamp = _dt.datetime.now().strftime("%H:%M:%S")
        self._log.appendPlainText(f"[{stamp}] {message}")

    def _show_about(self) -> None:
        from PySide6.QtWidgets import QMessageBox

        QMessageBox.information(
            self,
            "关于 AutoXPS",
            "AutoXPS —— XPS 数据自动处理分析平台\n\n"
            "CNN 相定量（MC-Dropout）+ lmfit 包络精修 + 教材金律化学态归属\n\n"
            "作者：苏州国家实验室-分析测试与仪器平台 刘嘉辉 / 胡云\n\n"
            "依赖：PyTorch · PySide6 · pyqtgraph · lmfit\n"
            "方法：xpsdeeplearning (Apache-2.0) · inelasticscattering (MIT)",
        )

    def _show_guide(self) -> None:
        from PySide6.QtWidgets import QMessageBox

        from autoxps.gui.guide import GuideWindow

        if self._guide is None:
            self._guide = GuideWindow(self)
        if self._guide.load():  # 每次打开都回到指南开头
            self._guide.show()
            self._guide.raise_()
            self._guide.activateWindow()
        else:
            QMessageBox.information(self, "使用指南", self._guide.toPlainText())

    def _on_export_clicked(self) -> None:
        if not self._has_exportable_results():
            self._feedback("[提示] 先完成一次分析或化学态归属再导出")
            return
        default = _suggest_export_name(self._current_region) if self._current_region else "工作区_报告.xlsx"
        path, _ = QFileDialog.getSaveFileName(
            self, "导出全部已完成结果", default, "Excel (*.xlsx)"
        )
        if not path:
            return
        try:
            out, extra = self._export_workbook(path)
        except Exception as exc:  # noqa: BLE001
            self._feedback(f"[导出失败] {exc}")
            return
        self._log_line(f"[导出] {extra} → {out}")

    def _has_exportable_results(self) -> bool:
        return bool(self._analyses or (self._identify is not None and self._identify_rows()))


def _table_page(table):
    """把表格/占位包进带边距的页容器。"""
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(6, 6, 6, 6)
    if table is not None:
        layout.addWidget(table)
    return page


def _text_item(text: str):
    from PySide6.QtWidgets import QTableWidgetItem

    return QTableWidgetItem(text)


def _identify_cell(text: str, col: int):
    """显示短来源及判定摘要，完整证据说明保留在提示、会话与报告中。"""
    label = text
    source, separator, region = text.rpartition(" · ")
    if col == 0 and separator:
        label = f"{Path(source).name} · {region}"
    if col == 5:
        label = text.split("（需补测或复核：", 1)[0]
    item = _text_item(label)
    item.setData(Qt.UserRole, text)
    item.setToolTip(text)
    return item


def _identify_value(item) -> str:
    if item is None:
        return ""
    value = item.data(Qt.UserRole)
    return item.text() if value is None else str(value)


def _cnn_view(analysis: dict) -> dict:
    """报告用的 CNN 子集（phases/fractions/std）。"""
    return {
        "phases": analysis["phases"],
        "fractions": analysis["fractions"],
        "std": analysis["std"],
    }


_CALIBRATION_NAMES = (  # 位移依据（引擎 ChargeShift.source 的开头）→ 日志里的说法
    ("C1s 吸附碳", "按 C1s 吸附碳校准"),
    ("手动荷电校准", "手动荷电校准"),
    ("沿用同位置剖析循环", "沿用同位置剖析循环的校准"),
    ("沿用同位置的手动荷电校准", "沿用同位置剖析循环的手动校准"),
    ("未校准，保留原轴", "未能校准，保留原轴（归属标为证据不足）"),
    ("未测 C1s", "未测 C1s，未做荷电校准（保留原轴）"),
)


def _calibration_name(source: str) -> str:
    """位移依据在日志里的说法；认不出的依据返回空串。"""
    return next((label for start, label in _CALIBRATION_NAMES if source.startswith(start)), "")


def _shift_range_text(applied: set[float]) -> str:
    """一类谱的荷电位移：只有一个值时写这个值，多个值时写范围与个数；都按原轴（位移为 0）时不写。"""
    values = sorted(value for value in applied if value)
    if len(values) == 1:
        return f"，位移 {values[0]:+.2f} eV"
    if values:
        return f"，位移 {values[0]:+.2f}~{values[-1]:+.2f} eV（共 {len(values)} 个不同值）"
    return ""


def _calibration_log_line(reports) -> str:
    """归属日志里的荷电校准说明：每种位移依据各写谱数与位移范围；报告不带位移依据时为空串。"""
    counts: dict[str, int] = {}
    shifts: dict[str, set[float]] = {}
    for rep in reports:
        name = _calibration_name(str(getattr(rep, "calibration", "")))
        if name:
            counts[name] = counts.get(name, 0) + 1
            shifts.setdefault(name, set()).add(rep.shift_applied)
    parts = [
        f"{name} {counts[name]} 条{_shift_range_text(shifts[name])}"
        for _, name in _CALIBRATION_NAMES
        if name in counts
    ]
    return ("[金律] 荷电校准：" + "；".join(parts)) if parts else ""


def _identify_row_values(rep) -> list[str]:
    """归属表一行六列的取值（无匹配时用占位符）。"""
    best = rep.best
    return [
        f"{rep.source} · {rep.region}" if getattr(rep, "source", "") else rep.region,
        f"{rep.element} {rep.orbital}",
        f"{rep.be_measured:.2f}",
        best.state if best is not None else "—",
        f"{best.z_total:.2f}" if best is not None else "—",
        best.verdict if best is not None else "无匹配",
    ]
