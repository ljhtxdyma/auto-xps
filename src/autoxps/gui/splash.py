"""启动画面（学习 KherveFitting 的品牌式 Splash：无边框置顶 + 底部进度字）。

品牌图是静态 PNG 资产（KherveFitting 同款做法），由
scripts/make_splash.py 生成（照片底图、无压暗条）；运行时只负责加载与
纯色兜底。入口在**重型依赖（torch 等）导入之前**就构造并上屏本画面
（见 ``autoxps.__main__`` 时序），显著改善体感启动速度。
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import QApplication, QSplashScreen

from autoxps.gui.theme import COLORS
from autoxps.paths import asset_path

_W, _H = 640, 400
_SPLASH_PNG = asset_path("splash.png")
_MSG_ON_ART = QColor("#1D3557")  # 深藏青：浅色照片底上的进度字
_MSG_ON_FILL = QColor("#FFFFFF")  # 纯色兜底底上的白字


def build_splash_pixmap() -> QPixmap:
    """品牌启动图：优先加载资产，缺失时纯色底兜底。"""
    if _SPLASH_PNG.exists():
        pix = QPixmap(str(_SPLASH_PNG))
        if not pix.isNull():
            return pix
    pix = QPixmap(_W, _H)
    pix.fill(QColor(COLORS["primary"]))  # 兜底纯色；进度字色由 AutoXPSSplash 决定
    return pix


class AutoXPSSplash(QSplashScreen):
    """品牌启动画面：构造即上屏（杜绝"建了没 show"的隐形 bug），底部居中进度字。

    进度字色自适应：照片底图整体浅色暖调用深藏青；纯色兜底（主题蓝）用白。
    """

    def __init__(self) -> None:
        super().__init__(build_splash_pixmap())
        self.setWindowFlag(Qt.WindowStaysOnTopHint)
        self._msg_color = _MSG_ON_ART if _uses_artwork() else _MSG_ON_FILL
        self.show()  # 构造即显示；入口无需（也可重复）调用 show()
        self.show_message("正在启动…")

    def show_message(self, message: str) -> None:
        self.showMessage(
            message,
            Qt.AlignBottom | Qt.AlignHCenter,
            self._msg_color,
        )
        QApplication.processEvents()


def _uses_artwork() -> bool:
    """是否加载到了照片底图（决定进度字色）：与 build_splash_pixmap 的判断一致——文件在但读不出
    （损坏的资产）时用的是纯色兜底，进度字也按兜底取色。"""
    return _SPLASH_PNG.exists() and not QPixmap(str(_SPLASH_PNG)).isNull()
