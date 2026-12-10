"""Bounded decoder for the verified, single-directory Vision DSET major-2 layout.

Format facts were checked against the public Yohko/importtool sample; its
adapted schema is separately licensed. General marker trees are not inferred.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct

from autoxps.core.importers.kratos_dset_schema import FIELDS


@dataclass
class Cursor:
    raw: bytes
    pos: int
    end: int

    def take(self, size: int) -> bytes:
        if size < 0 or self.pos + size > self.end:
            raise ValueError(f"DSET 字段长度越界或文件截断: offset {self.pos}, bytes {size}")
        result = self.raw[self.pos:self.pos + size]
        self.pos += size
        return result

    def unpack(self, fmt: str) -> tuple:
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))

    def word(self) -> int:
        return self.unpack(">I")[0]


@dataclass
class DSETObject:
    identifier: int
    name: str
    flags: tuple[int, int]
    offset: int
    end: int
    fields: dict[int, dict]

    @property
    def values(self) -> dict:
        return {identifier: field["value"] for identifier, field in self.fields.items()}

    def metadata(self) -> dict:
        return {"object_id": self.identifier, "name": self.name, "flags": list(self.flags),
                "offset": self.offset, "end": self.end,
                "fields": {str(key): value for key, value in self.fields.items()}}


def _finite(value):
    values = value if isinstance(value, list) else [value]
    if any(isinstance(item, float) and not math.isfinite(item) for item in values):
        raise ValueError("DSET 字段包含非有限数值")
    return value


def _value(cursor: Cursor, kind: int):
    if kind == 6:
        raw = cursor.take(cursor.word() * 4)
        try:
            return raw.decode("utf-32-be").rstrip("\0")
        except UnicodeDecodeError as exc:
            raise ValueError("DSET 字符串编码无效") from exc
    if kind in {3, 5}:
        return _finite(cursor.unpack({3: ">i", 5: ">d"}[kind])[0])
    fmt = {33: ">i", 34: ">f", 35: ">d"}[kind]
    data = cursor.take(cursor.word() * struct.calcsize(fmt))
    return _finite([item[0] for item in struct.iter_unpack(fmt, data)])


def _field(cursor: Cursor, fields: dict, identifier: int, scope: str) -> None:
    if identifier not in FIELDS:
        raise ValueError(f"DSET 未知字段 ID {identifier}；不能猜测字段长度")
    if identifier in fields:
        raise ValueError(f"DSET 重复字段 ID {identifier}；不支持此对象层级")
    kind, label = FIELDS[identifier]
    if kind == 0:
        raise ValueError("DSET 不支持嵌套对象布局")
    offset = cursor.pos - 4
    value = _value(cursor, kind)
    fields[identifier] = {"offset": offset, "type": kind, "label": label,
                          "scope": scope, "value": value}


def _transmission(cursor: Cursor, fields: dict) -> None:
    marker_offset = cursor.pos - 4
    if cursor.take(12) != bytes(12):
        raise ValueError("DSET 传输函数起始标记不受支持")
    fields[5587] = {"offset": marker_offset, "type": 0, "label": FIELDS[5587][1],
                    "scope": "root", "value": None}
    for expected in (5615, 5616):
        if cursor.word() != expected:
            raise ValueError("DSET 传输函数字段/顺序不受支持")
        _field(cursor, fields, expected, "transmission")
    if cursor.take(16) != bytes(16) or cursor.pos != cursor.end:
        raise ValueError("DSET 传输函数结束标记或额外层级不受支持")


def _fields(cursor: Cursor) -> dict:
    fields = {}
    while cursor.pos < cursor.end:
        identifier = cursor.word()
        if identifier == 0:
            if cursor.take(4) != bytes(4) or cursor.pos != cursor.end:
                raise ValueError("DSET 对象结束标记或层级不受支持")
            return fields
        if identifier == 5587:
            _transmission(cursor, fields)
            return fields
        if identifier in {5615, 5616}:
            raise ValueError("DSET 传输函数字段出现在错误对象层级")
        _field(cursor, fields, identifier, "root")
    raise ValueError("DSET 对象缺少结束标记")


def _read_object(raw: bytes, entry: tuple, identifier: int, expected_start: int) -> DSETObject:
    flag1, flag2, name, start, repeated = entry
    if start != repeated:
        raise ValueError("DSET 分裂对象尚未验证")
    if start != expected_start:
        raise ValueError("DSET 对象偏移不连续或重叠，不属于已验证布局")
    head = Cursor(raw, start, len(raw))
    length, block_id, zero1, zero2 = head.unpack(">4I")
    end = (start + 4) + length
    if end > len(raw) or length < 20 or length % 4:
        raise ValueError("DSET 对象块长度无效/截断")
    if (block_id, zero1, zero2) != (identifier, 0, 0):
        raise ValueError("DSET 对象编号或头标记无效")
    fields = _fields(Cursor(raw, head.pos, end))
    return DSETObject(identifier, name.decode("latin1").rstrip("\0"),
                      (flag1, flag2), start, end, fields)


def _header(raw: bytes) -> tuple[dict, int, int]:
    magic, major, hint, boundary, directory, count = Cursor(raw, 0, len(raw)).unpack(">6I")
    if magic != 56833 or major != 2:
        raise ValueError("DSET magic/版本不受支持；仅验证 Vision major 2")
    if (boundary, directory) != (1024, 1036) or not 1 <= count <= 64:
        raise ValueError("DSET 头/目录布局不受支持")
    cursor = Cursor(raw, boundary, len(raw))
    if cursor.unpack(">3I") != (1024, 1024, 12):
        raise ValueError("DSET 动态目录头不受支持")
    metadata = {"magic": magic, "major": major, "comment_hint": hint,
                "directory_offset": directory, "object_count": count,
                "comment_bytes_hex": raw[24:boundary].hex()}
    return metadata, directory, count


def parse_dset(raw: bytes) -> tuple[dict, list[DSETObject]]:
    """Reject unverified layouts rather than search bytes for a plausible array."""
    header, directory, count = _header(raw)
    cursor = Cursor(raw, directory, len(raw))
    if cursor.word() != 0:
        raise ValueError("DSET 链接目录尚未验证")
    entries = [cursor.unpack(">HH16sII") for _ in range(count)]
    padding = cursor.take((64 - count) * 28)
    if any(padding):
        raise ValueError("DSET 声明对象数与目录尾数据不符")
    objects, next_start = [], cursor.pos
    for identifier, entry in enumerate(entries, 1):
        obj = _read_object(raw, entry, identifier, next_start)
        objects.append(obj)
        next_start = obj.end
    if next_start != len(raw):
        raise ValueError("DSET 文件尾存在未声明对象或数据")
    return header, objects
