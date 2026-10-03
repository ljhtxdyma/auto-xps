"""离屏渲染 GUI 截图用于视觉自检（QT_QPA_PLATFORM=offscreen → PNG）。

用法：.venv/Scripts/python scripts/gui_screenshot.py [输出.png]
流程：真实模型加载 CoOx → 选中 Co2p → 同步跑 CNN+精修 → 渲染窗口。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import autoxps._prelude  # noqa: F401, E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from autoxps.gui.theme import apply_theme  # noqa: E402

COOX = ROOT.parent / "KherveFitting_1.921" / "Backup" / "CoOx_26g03_085309.json"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "notes" / "gui_preview.png"


def _load_cjk_font() -> None:
    """离屏平台枚举不到系统字体，直接加载字体文件。"""
    from PySide6.QtGui import QFontDatabase

    for path in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if Path(path).exists() and QFontDatabase.addApplicationFont(path) >= 0:
            print(f"字体已加载: {path}")
            return


def main() -> int:
    app = QApplication([])
    _load_cjk_font()
    apply_theme(app)
    from autoxps.fit.refine import refine
    from autoxps.gui.main_window import MainWindow
    from autoxps.gui.splash import AutoXPSSplash
    from autoxps.ml.predict import PhasePredictor

    splash = AutoXPSSplash()
    splash.grab().save(str(OUT.parent / "splash_preview.png"))
    print(f"启动画面 → {OUT.parent / 'splash_preview.png'}")

    win = MainWindow()
    win.load_file(COOX)
    win._tabs.setCurrentIndex(0)  # Co2p 区域页
    region = win._current_region
    assert region is not None and region.name.startswith("Co2p")

    predictor = PhasePredictor.load(ROOT / "data/models/co2p", ROOT / "data/references")
    cnn = predictor.predict(region)
    cnn["refined"] = refine(region, predictor.library, init_fractions=cnn["fractions"])
    win._on_analysis_done(cnn)
    win._toggle_view("residual", True)  # 残差开关预览

    OUT.parent.mkdir(parents=True, exist_ok=True)
    win.resize(1400, 860)
    win.grab().save(str(OUT))
    print(f"截图 → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
