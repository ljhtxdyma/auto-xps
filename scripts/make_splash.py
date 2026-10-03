"""生成启动画面品牌图 data/assets/splash.png（一次性资产工具）。

底图 data/assets/splash_source.jpg（用户提供，1920×1200，与 640×400 同为
16:10，等比缩放不变形）。原画整体浅色暖调，**不加任何压暗条/底衬**，
仅左上叠加描边品牌字（用户要求画面上下不出现黑色阴影）；底部加载进度
由运行时以深藏青字绘制（见 autoxps/gui/splash.py）。改图后重跑即可。

用法：.venv/Scripts/python scripts/make_splash.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "assets" / "splash_source.jpg"
OUT = ROOT / "data" / "assets" / "splash.png"

_W, _H = 640, 400
_TITLE = "AutoXPS"
_SUBTITLE = "苏州国家实验室-分析测试与仪器平台 · 刘嘉辉 / 胡云"


def _load_fonts() -> tuple[ImageFont.FreeTypeFont, ImageFont.FreeTypeFont]:
    for bold, regular in ((r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc"),):
        try:
            return (ImageFont.truetype(bold, 34), ImageFont.truetype(regular, 12))
        except OSError:
            continue
    raise RuntimeError("未找到中文字体 msyhbd.ttc / msyh.ttc")


def build_splash() -> Image.Image:
    base = Image.open(SRC).convert("RGB").resize((_W, _H), Image.LANCZOS)
    out = base.convert("RGBA")

    d = ImageDraw.Draw(out)
    title_font, sub_font = _load_fonts()
    d.text((22, 12), _TITLE, font=title_font, fill=(255, 255, 255, 255),
           stroke_width=3, stroke_fill=(8, 32, 70, 210))
    d.text((24, 58), _SUBTITLE, font=sub_font, fill=(255, 255, 255, 255),
           stroke_width=2, stroke_fill=(8, 32, 70, 180))
    return out.convert("RGB")


def main() -> None:
    if not SRC.exists():
        raise SystemExit(f"缺少底图 {SRC}（首次请先复制 开场画面.jpg 到该位置）")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    img = build_splash()
    assert img.size == (_W, _H)
    img.save(OUT)
    print(f"启动画面资产 → {OUT}（{_W}×{_H}，无压暗条）")


if __name__ == "__main__":
    main()
