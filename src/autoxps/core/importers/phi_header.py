"""PHI ASCII definitions; retain original fields without inventing calibration."""
from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np


@dataclass(frozen=True)
class SpectralDefinition:
    identifier: int
    name: str
    points: int
    step: float
    start: float
    stop: float
    scans: int | None


@dataclass(frozen=True)
class PHIHeader:
    text: str
    fields: dict[str, list[str]]
    file_type: str
    regions: list[SpectralDefinition]
    areas: list[int]
    cycles: int | None
    hv: float | None


def separate_header(raw: bytes) -> tuple[str, bytes]:
    """Consume the line delimiter exactly: never strip bytes from binary data."""
    marker = re.search(rb"(?:\r\n|\n)EOFH(?:\r\n|\n)", raw)
    if not raw.startswith(b"SOFH") or marker is None:
        raise ValueError("PHI 文件缺少 SOFH/EOFH 头终界")
    header = raw[:marker.start()]
    try:
        text = header.decode("utf-8")
    except UnicodeDecodeError:
        text = header.decode("latin-1")  # byte-preserving fallback for old PC headers
    return text, raw[marker.end():]


def header_fields(text: str) -> dict[str, list[str]]:
    fields: dict[str, list[str]] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            fields.setdefault(key.strip(), []).append(value.strip())
    return fields


def _one(fields: dict, key: str, default: str | None = None) -> str:
    values = fields.get(key, [default])
    if len(values) != 1 or values[0] is None:
        raise ValueError(f"PHI 头字段 {key} 缺失或重复")
    return values[0]


def _positive(value: str, label: str, limit: int = 10_000_000) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise ValueError(f"PHI {label} 必须为正整数") from exc
    if not 0 < number <= limit:
        raise ValueError(f"PHI {label} 超出合理范围: {number}")
    return number


def _scan_counts(fields: dict) -> dict[int, int]:
    scans = {}
    for value in fields.get("SpectralRegDef2", []):
        parts = value.split()
        if len(parts) < 3:
            raise ValueError("PHI SpectralRegDef2 扫描次数定义不完整")
        identifier = _positive(parts[0], "region id")
        if identifier in scans:
            raise ValueError("PHI SpectralRegDef2 区域编号重复")
        scans[identifier] = _positive(parts[2], "扫描次数")
    return scans


def _definition(value: str, scans: dict[int, int]) -> SpectralDefinition:
    parts = value.split()
    if len(parts) < 8:
        raise ValueError("PHI SpectralRegDef 区域定义不完整")
    identifier = _positive(parts[0], "region id")
    points = _positive(parts[4], "点数")
    step, start, stop = map(float, parts[5:8])
    _validate_axis(points, step, start, stop)
    return SpectralDefinition(identifier, parts[2], points, step, start, stop,
                              scans.get(identifier))


def _validate_axis(points: int, step: float, start: float, stop: float) -> None:
    if points < 2 or not np.isfinite([step, start, stop]).all() or start == stop:
        raise ValueError("PHI 区域能量轴定义异常")
    if step == 0:
        raise ValueError("PHI 区域步长不能为零")
    difference = abs(abs(stop - start) - abs(step) * (points - 1))
    if difference > abs(step) / 2 + 5e-4:
        raise ValueError("PHI 区域点数、步长与能量端点不一致")


def _areas(fields: dict) -> list[int]:
    count = _positive(_one(fields, "NoSpatialArea"), "区域数量", 4096)
    values = fields.get("SpatialAreaDef", [])
    identifiers = [_positive(value.split()[0], "area id") for value in values if value.split()]
    if len(identifiers) != count or len(set(identifiers)) != count:
        raise ValueError("PHI SpatialAreaDef 数量不符或编号重复")
    return identifiers


def _photon_energy(fields: dict) -> float | None:
    if "XraySource" not in fields:
        return None
    parts = _one(fields, "XraySource").split()
    if len(parts) < 2:
        raise ValueError("PHI XraySource 定义不完整")
    hv = float(parts[1])
    if not np.isfinite(hv) or hv <= 0:
        raise ValueError("PHI XraySource 光子能量必须为有限正值")
    return hv


def parse_header(text: str) -> PHIHeader:
    fields = header_fields(text)
    file_type = _one(fields, "FileType")
    if file_type not in {"SPECTRUM", "DEPTHPRO"}:
        raise ValueError(f"不支持的 PHI FileType: {file_type}")
    if _one(fields, "Technique") != "XPS":
        raise ValueError("PHI 文件 Technique 不是 XPS")
    count = _positive(_one(fields, "NoSpectralReg"), "谱区数量", 4096)
    scans = _scan_counts(fields)
    regions = [_definition(value, scans) for value in fields.get("SpectralRegDef", [])]
    if len(regions) != count or len({region.identifier for region in regions}) != count:
        raise ValueError("PHI SpectralRegDef 数量不符或编号重复")
    cycles = _positive(_one(fields, "NoDPDataCyc"), "剖析循环数") if file_type == "DEPTHPRO" else None
    return PHIHeader(text, fields, file_type, regions, _areas(fields), cycles,
                     _photon_energy(fields))
