"""VAMAS (ISO 14976) 导入适配层。

解析由 ``autoxps_vamas``（改编自 xpsdeeplearning，Apache-2.0，见其 NOTICE）完成，
本模块只负责把其输出转换为 :class:`XPSRegion`。
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np

from autoxps.core.context import source_sample_key
from autoxps.core.model import XPSRegion
from autoxps_vamas.vamas_parser import VamasParser


def read_vamas(path: str | Path) -> list[XPSRegion]:
    """读取 VAMAS 文件，每个数据块一个区域。"""
    path = Path(path)
    parser = VamasParser()
    try:
        spectra = parser.parse_file(str(path))
    except (ValueError, IndexError, KeyError, TypeError, ArithmeticError) as exc:
        # 带上解析器给出的原因（例如“只支持 REGULAR 扫描”）：用户由此知道文件差在哪里。
        raise ValueError(f"{path.name} 无法解析为 VAMAS 文件（{_vamas_reason(exc)}）") from exc
    if not spectra:
        raise ValueError(f"{path.name} 不含有效 VAMAS 数据块")
    regions: list[XPSRegion] = []
    for spec, block in zip(spectra, parser.blocks, strict=True):
        _validate_axis_units(block)
        data = spec["data"]
        be = _to_binding_energy(np.asarray(data["x"], dtype=float), block)
        counts = np.asarray(data["y0"], dtype=float)
        if not np.all(np.isfinite(counts)):
            raise ValueError("VAMAS 强度必须全部为有限数值")
        counts = np.clip(counts, 0.0, None)  # 原始基线噪声可为负，裁到 0；没有负值时结果不变
        name = str(spec.get("spectrum_type") or path.stem)
        regions.append(
            XPSRegion(
                name=name,
                be=be,
                counts=counts,
                meta=_metadata(spec, block, path, parser.header.expMode),
            )
        )
    return regions


def _vamas_reason(exc: BaseException) -> str:
    """解析器自己给出的原因原样保留；只有 Python 报错时（编码、越界、数值转换）说成能据以处理的原因。"""
    if isinstance(exc, UnicodeDecodeError):
        return "不是 UTF-8 文本：可能是二进制文件、以其他编码保存的文本或损坏的导出"
    if isinstance(exc, IndexError):
        return "文件提前结束或缺少数据块：声明的内容超出了文件实际长度"
    if isinstance(exc, KeyError):
        return f"缺少规范要求的数据块字段：{exc}"
    if str(exc) == "VAMAS ordinate values are truncated":
        return "数据块中途结束：声明的数值行数多于文件实际内容"
    if str(exc).startswith(("invalid literal for", "could not convert string to float")):
        return "块结构与规范不符：某一行的内容不是规定的数值"
    return f"格式不符：{exc}"


def _source_energy(block) -> float:
    """缺值保留旧 Al Kα 回退；显式非法能量不能参与俄歇换算。"""
    value = getattr(block, "sourceEnergy", None)
    hv = 1486.6 if value in (None, "", 0.) else float(value)
    if not np.isfinite(hv) or hv <= 0:
        raise ValueError("VAMAS 光源能量必须为有限正数")
    return hv


def _metadata(spec, block, path: Path, mode: str) -> dict:
    meta = {"origin": "VAMAS", "group": spec.get("group_name"),
            "hv": _source_energy(block), "original_axis": block.abscissaLabel,
            "counts_unit": block.variableUnits1, "scans": block.noScans}
    if mode == "MAP":
        meta.update(_map_identity(block, path))
    return meta


def _map_identity(block, path: Path) -> dict:
    x, y = getattr(block, "x_coord", ""), getattr(block, "y_coord", "")
    sample = str(block.sampleID)
    canonical_x = _canonical_coordinate(x, "x", path)
    canonical_y = _canonical_coordinate(y, "y", path)
    return {"vamas_mode": "MAP", "vamas_sample_id": sample, "map_x": x, "map_y": y,
            "sample_id": source_sample_key(path, "vamas-map", sample, canonical_x, canonical_y)}


def _canonical_coordinate(raw: str, axis: str, path: Path) -> str:
    """从 Decimal 元组无损归一坐标；不受上下文精度或指数大小影响。"""
    if not isinstance(raw, str):
        raise ValueError(f"{path.name} VAMAS MAP {axis} 坐标必须为原始文本")
    try:
        coordinate = Decimal(raw)
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError(f"{path.name} VAMAS MAP {axis} 坐标缺失或无效") from exc
    if not coordinate.is_finite():
        raise ValueError(f"{path.name} VAMAS MAP {axis} 坐标必须为有限数值")
    sign, digits, exponent = coordinate.as_tuple()
    coefficient = "".join(str(digit) for digit in digits)
    significant = coefficient.rstrip("0")
    if not significant:
        return "0"
    exponent += len(coefficient) - len(significant)
    return f"{'-' if sign else ''}{significant}e{exponent}"


def _to_binding_energy(axis: np.ndarray, block) -> np.ndarray:
    """动能轴（Kratos Axis/岛津常见）按块内源能量换算为结合能。"""
    label = " ".join(str(getattr(block, "abscissaLabel", "")).casefold().split())
    if label in {"kinetic energy", "ke", "k.e."}:
        return _source_energy(block) - axis
    if label in {"binding energy", "be", "b.e."}:
        return axis
    raise ValueError(f"VAMAS 能量轴类型不明确: {label!r}")


def _validate_axis_units(block) -> None:
    """文件导入必须明确提供 eV；私有换算函数保留无单位参数合同。"""
    units = str(getattr(block, "abscissaUnits", "")).strip().casefold()
    if units != "ev":
        raise ValueError(f"VAMAS 能量轴单位必须为 eV: {units!r}")
