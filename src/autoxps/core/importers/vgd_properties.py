"""已验证 Thermo 单维 VGD 的 typed 光源字段；不搜索无关浮点数。"""
from __future__ import annotations

import struct

import numpy as np

_PROPERTY_STREAM = "\x05Q5nw4m3lIjudbfwyAayojlptCa"
_FORMAT_ID = bytes.fromhex("f037eb595f28d1118ac5006097d69b02")
_FALLBACK_WARNING = "未找到已验证的光源能量字段，按兼容设置使用 Al Kα 1486.6 eV；请核对仪器设置。"


def positive_energy(value: float) -> float:
    if isinstance(value, bool):
        raise ValueError("VGD 光源能量必须为有限正数")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("VGD 光源能量必须为有限正数") from exc
    if not np.isfinite(value) or value <= 0:
        raise ValueError("VGD 光源能量必须为有限正数")
    return value


def source_metadata(ole, explicit: float | None, fallback: float) -> dict:
    """缺失字段可见回退；出现但损坏的字段不能被回退掩盖。"""
    value = None
    if ole.exists(_PROPERTY_STREAM):
        value = _source_property(ole.openstream(_PROPERTY_STREAM).read())
    if value is not None:
        value = positive_energy(value)
    if explicit is not None:
        return {"hv": positive_energy(explicit), "hv_source": "explicit"}
    if value is None:
        return {"hv": fallback, "hv_source": "fallback-al-ka", "import_warnings": [_FALLBACK_WARNING]}
    return {"hv": value, "hv_source": "vgd-property:105"}


def _property_section(data: bytes) -> tuple[int, int, int]:
    if len(data) < 56:
        raise ValueError("VGD 光源属性流过短")
    if data[:4] != b"\xfe\xff\x00\x00" or data[28:44] != _FORMAT_ID:
        raise ValueError("VGD 光源属性流布局不受支持")
    sets, start = struct.unpack_from("<I", data, 24)[0], struct.unpack_from("<I", data, 44)[0]
    if sets != 1 or not 48 <= start <= len(data) - 8:
        raise ValueError("VGD 光源属性目录偏移无效")
    size, count = struct.unpack_from("<II", data, start)
    if size != len(data) - start or 8 + count * 8 > size:
        raise ValueError("VGD 光源属性目录长度无效")
    return start, size, count


def _property_offsets(data: bytes, start: int, size: int, count: int) -> dict[int, int]:
    offsets = {}
    positions = set()
    table_end = 8 + count * 8
    for index in range(count):
        key, offset = struct.unpack_from("<II", data, (start + 8) + index * 8)
        if key in offsets or offset in positions or not table_end <= offset <= size - 4:
            raise ValueError("VGD 光源属性目录重复或越界")
        offsets[key] = start + offset
        positions.add(offset)
    return offsets


def _source_property(data: bytes) -> float | None:
    """property105/type4 在当前41个真实样例中与光源能量相符。"""
    start, size, count = _property_section(data)
    offsets = _property_offsets(data, start, size, count)
    position = offsets.get(105)
    if position is None:
        return None
    end = min((value for value in offsets.values() if value > position), default=start + size)
    if end - position < 8:
        raise ValueError("VGD 光源能量字段被截断")
    kind, value = struct.unpack_from("<If", data, position)
    if kind != 4:
        raise ValueError("VGD 光源能量字段类型不受支持")
    return value
