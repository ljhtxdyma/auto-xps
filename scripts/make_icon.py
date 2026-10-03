r"""生成 AutoXPS 应用图标 data/assets/app.ico。

底图 data/assets/icon_source.png（用户提供，1254×1254 XPS 谱仪实拍），
忠实转换不做再加工；LANCZOS 高质量缩放出 16~256 七个尺寸。
源图由 E:\KherveFitting\ico.png 首次复制入库，保证可复现。

用法：``python scripts/make_icon.py``
"""
from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "assets" / "icon_source.png"
ORIGIN = Path(r"E:\KherveFitting\ico.png")  # 首次取图位置（用户提供）
OUT_ICO = ROOT / "data" / "assets" / "app.ico"
OUT_PREVIEW = ROOT / "docs" / "notes" / "icon_preview.png"

_SIZES = (16, 24, 32, 48, 64, 128, 256)


def ensure_source() -> None:
    if not SRC.exists():
        if not ORIGIN.exists():
            raise SystemExit(f"缺少图标底图 {SRC}（且未找到原始位置 {ORIGIN}）")
        shutil.copy2(ORIGIN, SRC)


def main() -> None:
    ensure_source()
    master = Image.open(SRC).convert("RGBA")
    if master.width != master.height:
        raise SystemExit(f"图标底图应为正方形，当前 {master.size}")
    OUT_ICO.parent.mkdir(parents=True, exist_ok=True)
    master.save(OUT_ICO, format="ICO", sizes=[(s, s) for s in _SIZES])
    OUT_PREVIEW.parent.mkdir(parents=True, exist_ok=True)
    master.resize((256, 256), Image.LANCZOS).save(OUT_PREVIEW)
    print(f"图标已生成 {OUT_ICO}（{len(_SIZES)} 个尺寸）+ 预览 {OUT_PREVIEW}")


if __name__ == "__main__":
    main()
