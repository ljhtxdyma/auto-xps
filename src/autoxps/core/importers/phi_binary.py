"""Strict PHI trace-table decoding, independent of the numerical analysis layer.

Format interpretation informed by pynxtools-xps (Apache-2.0), commit
44cad6c99c18bace753984f9009451a993784117, and its public PHI fixtures.
The true 16-byte global header and per-trace type/unit fields are checked here.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct

import numpy as np


@dataclass(frozen=True)
class PHITrace:
    index: int
    words: tuple[int, ...]
    points: int
    frames: int
    unit: str
    dtype: str
    size: int
    offset: int
    axis_labels: tuple[str, str]

    def metadata(self) -> dict:
        return {"trace_index": self.index, "descriptor_uint32": list(self.words),
                "points": self.points, "stored_frames": self.frames, "unit": self.unit,
                "dtype": self.dtype, "binary_length": self.size, "binary_offset": self.offset,
                "axis_labels": list(self.axis_labels)}


def _text_field(raw: bytes) -> str:
    try:
        return raw.split(b"\0", 1)[0].decode("ascii").strip()
    except UnicodeDecodeError as exc:
        raise ValueError("PHI descriptor 单位或数据类型不是 ASCII") from exc


def _trace(data: bytes, index: int) -> PHITrace:
    raw = data[16 + 96 * index:16 + 96 * (index + 1)]
    words = struct.unpack("<24I", raw)
    unit, dtype = _text_field(raw[56:72]), _text_field(raw[72:76])
    if dtype not in {"f4", "f8", "u1"}:
        raise ValueError(f"PHI trace {index} 不支持的数据类型: {dtype!r}")
    points, frames, size, offset = words[5], words[6], words[19], words[20]
    if not points or not frames or points * frames > 50_000_000:
        raise ValueError(f"PHI trace {index} 点数或存储帧数异常")
    if size != (points * frames) * np.dtype(dtype).itemsize:
        raise ValueError(f"PHI trace {index} 数据类型、维度与字节数不一致")
    axes = (_text_field(raw[32:36]), _text_field(raw[40:44]))
    return PHITrace(index, words, points, frames, unit, dtype, size, offset, axes)


def parse_traces(data: bytes) -> list[PHITrace]:
    if len(data) < 16:
        raise ValueError("PHI 二进制全局头被截断")
    group, count, trace_bytes, header_bytes = struct.unpack_from("<4I", data)
    if group != 1 or header_bytes != 16 or not 0 < count <= 100_000:
        raise ValueError("PHI 不支持的二进制全局头或 trace 数量")
    if trace_bytes != count * 96 or header_bytes + trace_bytes > len(data):
        raise ValueError("PHI descriptor 表长度异常或被截断")
    traces = [_trace(data, index) for index in range(count)]
    _validate_ranges(traces, header_bytes + trace_bytes, len(data))
    return traces


def _validate_ranges(traces: list[PHITrace], header_end: int, data_end: int) -> None:
    end = header_end
    for trace in sorted(traces, key=lambda item: item.offset):
        if trace.offset < end:
            raise ValueError(f"PHI trace {trace.index} 数据块重叠或偏移落入 descriptor")
        end = trace.offset + trace.size
        if end > data_end:
            raise ValueError(f"PHI trace {trace.index} 数据块被截断")


def frame_counts(data: bytes, trace: PHITrace, frame: int) -> np.ndarray:
    offset = trace.offset + (frame * trace.points) * np.dtype(trace.dtype).itemsize
    return np.frombuffer(data, dtype="<" + trace.dtype, count=trace.points, offset=offset).astype(float)
