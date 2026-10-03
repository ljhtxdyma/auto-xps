"""CNN 相定量模型族：区域名 → 训练好的模型/参考谱目录。

三套已训模型与 GUI/CLI 共用；区域名匹配元素+2p（含 ``P4·Cu 2p`` 这类
位置前缀与空格变体），非 2p 区域（C1s/O1s/Survey/LMM 俄歇等）返回 None
——它们走教材金律归属（``autoxps.identify``），不做 CNN 相定量。
"""
from __future__ import annotations

import re
from pathlib import Path

from autoxps.paths import data_path

FAMILY_RE = re.compile(r"\b(co|cu|fe)\s*2p\d*", re.IGNORECASE)  # Fe2p3/Cu2p3 等半谱名同族

MODEL_FAMILIES: dict[str, tuple[Path, Path]] = {
    "co2p": (data_path("models", "co2p"), data_path("references")),
    "cu2p": (data_path("models", "cu2p"), data_path("references-cu2p")),
    "fe2p": (data_path("models", "fe2p"), data_path("references-fe2p")),
}

SUPPORTED_FAMILIES = "Co2p / Cu2p / Fe2p"


def family_of(region_name: str) -> str | None:
    """区域名 → 模型族（co2p/cu2p/fe2p）；不匹配返回 None。"""
    m = FAMILY_RE.search(region_name)
    return f"{m.group(1).lower()}2p" if m else None
