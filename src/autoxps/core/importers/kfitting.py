"""KherveFitting 工程文件（*.json）导入器。

只读取每个 core level 的 ``B.E.`` 与 ``Raw Data``；拟合细节（背景/峰）v1 忽略。
格式知识来源：对 KherveFitting 保存文件的观察，未复制其代码。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from autoxps.core.model import XPSRegion
from autoxps.core.context import source_sample_key

_CORE_NAME = re.compile(r"[A-Z][a-z]?\d[spdf](?:[1-9]/[1-9])?")
_AUGER_NAME = re.compile(r"[A-Z][a-z]?(?:LM[23]|LMM|KLL)")
_HALF_NAME = re.compile(r"(?:Co|Cu|Fe)2p3")


def read_kfitting(path: str | Path) -> list[XPSRegion]:
    """读取 Kfitting json 工程，返回全部 core level 区域。"""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path.name} 不是有效的 json/Kfitting 工程文件（{type(exc).__name__}）") from exc
    core = data.get("Core levels") if isinstance(data, dict) else None
    if not isinstance(core, dict) or not core:
        raise ValueError(f"{path.name} 不是 Kfitting 工程（缺少 Core levels）")
    regions: list[XPSRegion] = []
    sample_names = data.get("SampleNames", {})
    sample_rows = _sample_rows(sample_names)
    for name, entry in core.items():
        region = _read_region(path, name, entry, sample_names)
        region.meta.update(_sample_metadata(path, name, sample_rows))
        regions.append(region)
    return regions


def _sample_rows(sample_names) -> dict[str, str]:
    if not isinstance(sample_names, dict):
        return {}
    rows: dict[str, str] = {}
    for key, value in sample_names.items():
        if re.fullmatch(r"[+-]?[0-9]+", str(key)):
            row = _sample_row_key(key, value)
            if row in rows:
                raise ValueError("SampleNames 含有重复的数字样本行")
            rows[row] = value
    return rows


def _sample_row_key(key: str, value) -> str:
    canonical = str(int(key))
    if canonical != key or int(key) < 0 or not isinstance(value, str):
        raise ValueError("SampleNames 数字行必须是非负整数规范字符串，且显示名必须是字符串")
    return canonical


def _natural_orbital(name: str) -> bool:
    return bool(_CORE_NAME.fullmatch(name) or _AUGER_NAME.fullmatch(name) or _HALF_NAME.fullmatch(name))


def _sample_region(name: str, rows: dict[str, str]) -> tuple[str, str] | None:
    """只采用唯一可解释的已知轨道+样本行；固有末尾数字不盲剥。"""
    token = name.replace(" ", "")
    candidates = _sample_candidates(token, rows)
    if _natural_orbital(token):
        return (token, "0") if not candidates and "0" in rows else None
    return candidates[0] if len(candidates) == 1 else None


def _sample_candidates(token: str, rows: dict[str, str]) -> list[tuple[str, str]]:
    candidates = []
    for row in rows:
        if token.endswith(row):
            base = token[:-len(row)].removesuffix(".")
            if _natural_orbital(base):
                candidates.append((base, row))
    return candidates


def _sample_metadata(path: Path, name: str, rows: dict[str, str]) -> dict:
    if not rows:
        return {}
    resolved = _sample_region(name, rows)
    if resolved is None:
        return {"sample_id": source_sample_key(path, "kfitting-unresolved", name),
                "identity_warning": "无法确认样本分组，已按区域隔离；请核对 SampleNames 与区域名"}
    orbital, row = resolved
    return {"sample_id": source_sample_key(path, "kfitting-row", row),
            "kfitting_sample_index": row, "sample": rows[row], "canonical_orbital": orbital}


def _read_region(path, name, entry, sample_names):
    if not isinstance(entry, dict) or not {"B.E.", "Raw Data"} <= entry.keys():
        raise ValueError(f"{path.name} 区域 {name} 缺少 B.E./Raw Data 数组")
    meta = {"source": str(path)}
    if isinstance(sample_names, dict) and name in sample_names:
        meta["sample"] = sample_names[name]
    try:
        be = np.asarray(entry["B.E."], dtype=float)
        counts = np.asarray(entry["Raw Data"], dtype=float)
        return XPSRegion(name=name, be=be, counts=counts, meta=meta)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path.name} 区域 {name} 的光谱数组无效: {exc}") from exc
