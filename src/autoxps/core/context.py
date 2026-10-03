"""样本身份、可追溯来源与统一荷电校准上下文。"""
from __future__ import annotations

import json
import os
from pathlib import Path

from autoxps.core.model import XPSRegion


def _source(region: XPSRegion) -> str:
    return str(region.meta.get("source_path") or region.meta.get("source") or "")


def _canonical_path(path: str | Path) -> str:
    return os.path.normcase(str(Path(path).expanduser().resolve()))


def source_sample_key(path: str | Path, *parts: str) -> str:
    """新导入数据的明确身份；旧会话保存的 sample_id 不重新推导。"""
    return "sample:" + json.dumps([_canonical_path(path), *parts], ensure_ascii=False)


def orbital_name(region: XPSRegion) -> str:
    """可信导入元数据中的规范轨道；原区域名始终保留供显示/追溯。"""
    canonical = region.meta.get("canonical_orbital")
    return canonical if isinstance(canonical, str) and canonical else region.name


def _position(region: XPSRegion) -> str:
    position = region.meta.get("position")
    if position is not None:
        return str(position)
    return region.name.split("·", 1)[0].strip() if "·" in region.name else ""


def _context_tag(region: XPSRegion) -> str:
    group = region.meta.get("group")
    return str(group) if group is not None else _position(region)


def _sample_parts(region: XPSRegion) -> tuple[str, str]:
    source = _source(region)
    if not source:
        return "_unassigned", _context_tag(region)
    path = Path(source)
    if path.suffix.lower() == ".vgd":
        return _canonical_path(path.parent), ""
    if path.suffix.lower() in {".json", ".xlsx", ".xlsm"}:
        return _canonical_path(path), ""
    return _canonical_path(path), _context_tag(region)


def sample_key(region: XPSRegion) -> str:
    """持久样本键：显式 sample_id 优先，其次实际来源及组/位置。"""
    if not region.meta:
        return "_unassigned"
    explicit = region.meta.get("sample_id")
    if explicit:
        return str(explicit)
    source, context = _sample_parts(region)
    if source == "_unassigned" and not context:
        return "_unassigned"
    return "sample:" + json.dumps([source, context], ensure_ascii=False)


def bind_source(region: XPSRegion, import_path: str | Path) -> XPSRegion:
    """原位补全真实谱路径与样本身份，保留原始 source 和已绑定身份。"""
    if not region.meta.get("source_path"):
        region.meta["source_path"] = str(Path(_source(region) or import_path).expanduser().resolve())
    region.meta["import_source"] = str(Path(import_path).expanduser().resolve())
    if not region.meta.get("sample_id"):
        region.meta["sample_id"] = sample_key(region)
    return region


def _thermo_label(region: XPSRegion, source: Path) -> str:
    group = source.parent
    position = next((f"P{part}" for part in reversed(group.parts) if part.isdigit()), "")
    imported = Path(region.meta.get("import_source") or group)
    base = imported.stem if imported.suffix.lower() == ".vgx" else group.name
    return " · ".join(dict.fromkeys(part for part in (base, position) if part))


def sample_label(region: XPSRegion) -> str:
    """界面用简短样本名称；完整实际路径保留在 source_path。"""
    source = _source(region)
    if not source:
        return "未分组样本"
    path = Path(source)
    imported = _import_sample_label(region, path)
    if imported is not None:
        return imported
    if path.suffix.lower() == ".vgd":
        return _thermo_label(region, path)
    _, context = _sample_parts(region)
    return " · ".join(part for part in (path.stem, context) if part)


def _import_sample_label(region: XPSRegion, path: Path) -> str | None:
    meta = region.meta
    if meta.get("identity_warning"):
        return f"{path.stem} · 分组待确认 · {region.name}"
    if "kfitting_sample_index" in meta:
        return f"{path.stem} · 样本 {meta['kfitting_sample_index']} · {meta.get('sample', '')}"
    if meta.get("vamas_mode") == "MAP":
        return f"{path.stem} · {meta['vamas_sample_id']} · ({meta['map_x']}, {meta['map_y']})"
    return None


def effective_shift(
    region: XPSRegion, regions: list[XPSRegion], manual_shifts: dict[str, float] | None = None,
) -> float:
    """本样本共同位移；显式手动零值也覆盖 C1s 自动校准。"""
    key = sample_key(region)
    if manual_shifts is not None and key in manual_shifts:
        return float(manual_shifts[key])
    from autoxps.identify.engine import calibration_shift

    group = [candidate for candidate in regions if sample_key(candidate) == key]
    return calibration_shift(group)
