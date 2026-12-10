"""应用内使用指南：“帮助 → 使用指南”读取随程序分发的 Markdown 文档，不依赖浏览器或网络。

发行包沿用仓库的目录布局（``app_root()/docs/...``）。从使用指南出发沿相对链接可达的文档都在
``AutoXPS.spec`` 的 ``DOCS`` 里；链接指向的文件没有随安装分发时，窗口里写明原因，不去猜别的位置。
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QUrl, Qt
from PySide6.QtGui import QDesktopServices, QTextDocument
from PySide6.QtWidgets import QTextBrowser, QWidget

from autoxps import paths
from autoxps.gui import theme

GUIDE = "docs/public/user-guide.md"  # 相对应用根目录
_EXTERNAL = ("http", "https", "mailto")
_MISSING = ("这份文档没有随当前安装分发：{0}\n\n"
            "公开源码仓库的 docs/public/ 下有完整的使用指南（user-guide.md）。")
_STYLE = (  # setMarkdown 不套用样式表：先转成 HTML，再按主题给标题、表格和链接上色
    f"h1 {{ color: {theme.COLORS['text']}; font-size: 18pt; }}"
    f"h2 {{ color: {theme.COLORS['primary']}; font-size: 13pt; }}"
    f"h3 {{ color: {theme.COLORS['text']}; font-size: 11pt; }}"
    f"td {{ border-color: {theme.COLORS['border_strong']}; padding: 5px 8px; }}"
    f"a {{ color: {theme.COLORS['primary']}; }}"
)
# 标题里的相对字号（xx-large 等）会盖掉样式表给的字号，转成 HTML 后去掉。
_RELATIVE_SIZES = ("xx-large;", "x-large;", "large;")


def _root() -> Path:
    return paths.app_root().resolve()


def _loadable(path: Path) -> Path | None:
    """应用根目录内确实存在的文件；越过根目录的路径（例如 ../../Windows/…）和缺失的文件为 None。"""
    resolved = path.resolve()
    return resolved if resolved.is_relative_to(_root()) and resolved.is_file() else None


def _html(markdown: str) -> str:
    document = QTextDocument()
    document.setMarkdown(markdown)
    html = document.toHtml()
    for size in _RELATIVE_SIZES:
        html = html.replace(f" font-size:{size}", "")
    return html


class GuideWindow(QTextBrowser):
    """使用指南窗口：相对链接在窗口内切换，外部链接交给系统浏览器；关闭只是隐藏，主窗口留着一个实例。"""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowFlag(Qt.WindowType.Window, True)  # 独立窗口：盖在主窗口之上，随它最小化
        self.setWindowTitle("使用指南")
        self.setMinimumSize(520, 380)
        self.resize(880, 720)
        self.setOpenLinks(False)  # 链接统一交给 open_link
        self.document().setDefaultStyleSheet(_STYLE)
        self.anchorClicked.connect(self.open_link)
        self._directory: Path | None = None  # 当前文档所在目录，相对链接从这里出发

    def load(self, relative: str = GUIDE) -> bool:
        """显示一份文档；它没有随安装分发时在窗口里写明原因并返回 False。"""
        path = _loadable(_root() / relative)
        if path is None:
            self.setPlainText(_MISSING.format(relative))
            self._directory = None
            return False
        self._directory = path.parent
        self.setHtml(_html(path.read_text(encoding="utf-8")))
        return True

    def open_link(self, url: QUrl) -> None:
        """点链接：外部地址交给系统浏览器；相对链接只读应用根目录内随安装分发的文件。"""
        scheme = url.scheme()
        if scheme:
            if scheme in _EXTERNAL:
                QDesktopServices.openUrl(url)
            return
        if self._directory is not None:
            target = _loadable(self._directory / url.path())
            if target is not None:
                self.load(target.relative_to(_root()).as_posix())
