"""AutoXPS 视觉主题：浅蓝 + 白的现代科学分析软件风格。

集中定义设计令牌与全局 QSS；``apply_theme(app)`` 在 QApplication 创建后、
构建任何窗口前调用一次。中文按可用字体自动回退。
"""
from __future__ import annotations

from pathlib import Path

FONT_CANDIDATES = ["Microsoft YaHei UI", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]
FONT_SIZE = 10
FONT_FAMILY = FONT_CANDIDATES[0]  # 实际生效字体见 resolve_font()

COLORS = {
    "primary": "#1F7AE0",        # 科学蓝（主操作、强调）
    "primary_hover": "#1663BA",
    "primary_pressed": "#0F5197",
    "primary_tint": "#E8F1FC",   # 选中/悬停浅蓝底
    "primary_soft": "#D6E7FA",
    "window_bg": "#F4F8FC",      # 窗口底
    "panel": "#FFFFFF",          # 面板
    "border": "#DCE6F1",         # 细边框
    "border_strong": "#C3D4E6",
    "text": "#1C2B3A",           # 正文
    "text_secondary": "#5B7186", # 次要文字 / 轴
    "grid": "#E3EBF3",           # 画布网格
    "row_alt": "#F3F8FD",        # 表格斑马纹
    "success": "#2E9E6B",
    "warn": "#D97E00",
    "danger": "#D9534F",
    # 曲线调色板：柔和有序（蓝 → 青 → 橙 → 紫 → 玫红 → 绿）
    "curve_raw": "#24384D",
    "curve_model": "#1F7AE0",
    "curve_phase": ["#2D7DD2", "#E8862E", "#22A2A0", "#9B6BD5", "#DB6E8B", "#7CA93F"],
}


_FONT_FILES = (
    r"C:\Windows\Fonts\msyh.ttc",     # 微软雅黑
    r"C:\Windows\Fonts\simhei.ttf",   # 黑体
)
_FONT_INJECTED = False


def _inject_font_file(app) -> bool:
    """显式注入中文字体文件（offscreen/裁剪环境平台字体目录可能为空）。"""
    global _FONT_INJECTED
    if _FONT_INJECTED:
        return True
    from PySide6.QtGui import QFontDatabase

    for fp in _FONT_FILES:
        if Path(fp).exists() and QFontDatabase.addApplicationFont(fp) >= 0:
            _FONT_INJECTED = True
            return True
    return False


def resolve_font() -> str:
    """返回第一个可用的中文字体族（QApplication 已存在时调用）。

    平台字体目录为空（如 offscreen）时先尝试显式注入字体文件；
    仍无候选则保持默认族名（由调用方环境兜底）。
    """
    global FONT_FAMILY
    try:
        from PySide6.QtGui import QFontDatabase

        if not QFontDatabase.families():
            _inject_font_file(None)  # offscreen 等平台字体目录为空时显式注入
        for family in FONT_CANDIDATES:
            if family in QFontDatabase.families():
                FONT_FAMILY = family
                return family
    except Exception:  # 无 QApplication 时保持默认
        pass
    return FONT_FAMILY


def _qss(font: str) -> str:
    return f"""
* {{
    font-family: "{font}";
    font-size: {FONT_SIZE}pt;
    color: {COLORS['text']};
}}
QMainWindow, QDialog {{
    background: {COLORS['window_bg']};
}}
QTreeWidget, QTableWidget, QToolBar {{
    background: {COLORS['panel']};
    border: none;
    border-bottom: 1px solid {COLORS['border']};
    spacing: 4px;
    padding: 3px 6px;
}}
QToolBar QToolButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 5px;
    padding: 4px 8px;
}}
QToolBar QToolButton:hover {{
    background: {COLORS['primary_tint']};
    border-color: {COLORS['primary']};
}}
QToolBar QToolButton:checked {{
    background: {COLORS['primary']};
    color: #FFFFFF;
    border: 1px solid {COLORS['primary']};
}}
QTabWidget::pane {{
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
    background: {COLORS['panel']};
    top: -1px;
}}
QTabBar::tab {{
    background: {COLORS['window_bg']};
    color: {COLORS['text_secondary']};
    padding: 5px 14px;
    border: 1px solid {COLORS['border']};
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 2px;
}}
QTabBar::tab:selected {{
    background: {COLORS['panel']};
    color: {COLORS['primary']};
    font-weight: 600;
}}
QPlainTextEdit {{
    background: {COLORS['panel']};
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
    selection-background-color: {COLORS['primary_tint']};
    selection-color: {COLORS['text']};
}}
QTreeWidget {{
    outline: none;
    padding: 2px;
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
}}
QTreeWidget::item {{
    padding: 4px 6px;
    border-radius: 4px;
    margin: 1px 2px;
}}
QTreeWidget::item:hover {{
    background: {COLORS['primary_tint']};
}}
QTreeWidget::item:selected {{
    background: {COLORS['primary_soft']};
    color: {COLORS['text']};
}}
QTreeWidget:focus {{
    border-color: {COLORS['primary']};
}}
QLineEdit {{
    background: {COLORS['panel']};
    border: 1px solid {COLORS['border_strong']};
    border-radius: 6px;
    padding: 7px 9px;
    selection-background-color: {COLORS['primary_soft']};
    selection-color: {COLORS['text']};
}}
QLineEdit:focus {{
    border-color: {COLORS['primary']};
}}
QWidget#workspaceNavigation {{
    background: {COLORS['panel']};
    border: 1px solid {COLORS['border']};
    border-radius: 8px;
}}
QLabel#navigationTitle {{
    font-size: 11pt;
    font-weight: 600;
}}
QLabel#navigationSummary {{
    color: {COLORS['text_secondary']};
}}
QHeaderView::section {{
    background: {COLORS['window_bg']};
    color: {COLORS['text_secondary']};
    border: none;
    border-bottom: 1px solid {COLORS['border_strong']};
    padding: 6px 8px;
    font-weight: 600;
}}
QTableWidget {{
    gridline-color: {COLORS['grid']};
    alternate-background-color: {COLORS['row_alt']};
}}
QTableWidget::item {{
    padding: 5px 8px;
}}
QGraphicsView {{
    background: {COLORS['panel']};
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
}}
QPushButton {{
    background: {COLORS['panel']};
    border: 1px solid {COLORS['border_strong']};
    border-radius: 6px;
    padding: 8px 14px;
    font-weight: 600;
    min-height: 18px;
}}
QPushButton:hover {{
    background: {COLORS['primary_tint']};
    border-color: {COLORS['primary']};
}}
QPushButton:pressed {{
    background: {COLORS['primary_soft']};
}}
QPushButton:disabled {{
    color: {COLORS['text_secondary']};
    background: {COLORS['window_bg']};
}}
QPushButton#primaryBtn {{
    background: {COLORS['primary']};
    color: #FFFFFF;
    border: 1px solid {COLORS['primary']};
}}
QPushButton#primaryBtn:hover {{
    background: {COLORS['primary_hover']};
}}
QPushButton#primaryBtn:pressed {{
    background: {COLORS['primary_pressed']};
}}
QPushButton#sectionButton:checked {{
    background: {COLORS['primary_tint']};
    color: {COLORS['primary']};
    border: 1px solid {COLORS['primary']};
}}
QPushButton#sectionButton:checked:hover {{
    background: {COLORS['primary_soft']};
}}
QPlainTextEdit {{
    font-family: "Consolas";
    font-size: 8.5pt;
    color: {COLORS['text_secondary']};
    padding: 6px;
}}
QSplitter::handle {{
    background: transparent;
}}
QSplitter::handle:horizontal {{
    width: 8px;
}}
QMenuBar {{
    background: {COLORS['panel']};
    border-bottom: 1px solid {COLORS['border']};
}}
QMenuBar::item {{
    padding: 6px 10px;
    border-radius: 4px;
}}
QMenuBar::item:selected {{
    background: {COLORS['primary_tint']};
}}
QMenu {{
    background: {COLORS['panel']};
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
    padding: 4px;
}}
QMenu::item {{
    padding: 6px 24px 6px 12px;
    border-radius: 4px;
}}
QMenu::item:selected {{
    background: {COLORS['primary_tint']};
}}
QScrollBar:vertical {{
    background: transparent;
    width: 9px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {COLORS['border_strong']};
    border-radius: 4px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{
    background: {COLORS['primary']};
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 9px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: {COLORS['border_strong']};
    border-radius: 4px;
    min-width: 28px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {COLORS['primary']};
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    height: 0;
    width: 0;
}}
QStatusBar {{
    background: {COLORS['panel']};
    border-top: 1px solid {COLORS['border']};
    color: {COLORS['text_secondary']};
}}
QToolTip {{
    background: {COLORS['panel']};
    border: 1px solid {COLORS['border_strong']};
    padding: 4px;
}}
"""


def apply_theme(app) -> None:
    """应用全局主题（字体 + QSS + pyqtgraph 视觉）。必须在建窗口前调用。"""
    from PySide6.QtGui import QFont

    import pyqtgraph as pg

    font = resolve_font()
    app.setFont(QFont(font, FONT_SIZE))
    app.setStyleSheet(_qss(font))
    pg.setConfigOptions(
        antialias=True,
        background=COLORS["panel"],
        foreground=COLORS["text_secondary"],
    )
