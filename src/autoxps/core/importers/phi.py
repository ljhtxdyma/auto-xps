"""PHI .spe/.pro native import preserving every stored spectrum.

``read_phi`` is strict and follows descriptors. The older single-spectrum
``read_spe`` API also accepts the historical descriptor-free test format,
with an explicit warning; that compatibility path is never used by dispatch.
"""
from __future__ import annotations

import re
import struct
from pathlib import Path

import numpy as np

from autoxps.core.model import XPSRegion
from autoxps.core.context import bind_source, source_sample_key
from autoxps.core.importers.phi_binary import PHITrace, frame_counts, parse_traces
from autoxps.core.importers.phi_header import PHIHeader, parse_header, separate_header

_REG_DEF_RE = re.compile(
    r"^SpectralRegDef:\s*\d+\s+\d+\s+(\S+)\s+\d+\s+(\d+)\s+"
    r"([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)",
    re.MULTILINE,
)
_XRAY_RE = re.compile(r"^XraySource:\s*(\S+)\s+([0-9.]+)", re.MULTILINE)


def _parse_header(header: str) -> tuple[str, int, float, float, float | None]:
    m = _REG_DEF_RE.search(header)
    if not m:
        raise ValueError("spe 头缺少 SpectralRegDef 区域定义")
    name = m.group(1)
    n_points = int(m.group(2))
    start_be, stop_be = float(m.group(4)), float(m.group(5))
    hv = None
    xm = _XRAY_RE.search(header)
    if xm:
        hv = float(xm.group(2))
    if n_points <= 0:
        raise ValueError(f"spe 区域定义异常: {name} n={n_points} {start_be}~{stop_be}")
    # 实测 PHI 存在降序（主流）与升序（如 *Shifted.spe / 部分导出）两种轴方向，
    # 计数一律跟随轴序（counts[i] ↔ linspace(start, stop)[i]），后续统一排序
    return name, n_points, start_be, stop_be, hv


def _legacy_read_spe(path: str | Path) -> XPSRegion:
    """读取单个 .spe → 一个区域（结合能升序，原始计数转 float）。"""
    path = Path(path)
    raw = path.read_bytes()
    hdr_end = raw.find(b"EOFH")
    if hdr_end < 0:
        raise ValueError(f"{path.name} 缺少 EOFH 头终界（非 PHI spe 文件）")
    name, n_points, start_be, stop_be, hv = _parse_header(
        raw[:hdr_end].decode("utf-8", errors="replace")
    )
    blob = raw[hdr_end + 4 :].lstrip(b"\r\n")
    counts = np.frombuffer(blob[-4 * n_points :], dtype="<f4").astype(float)
    if len(counts) != n_points:
        raise ValueError(f"{path.name} 计数块长度 {len(counts)} ≠ 点数 {n_points}")
    if not np.isfinite(counts).all() or np.abs(counts).max() > 1e12:
        raise ValueError(f"{path.name} 计数块异常（疑似非标准变体或损坏文件）")
    be = np.linspace(start_be, stop_be, n_points)  # counts[0] ↔ start 端（双向）
    order = np.argsort(be)
    region = XPSRegion(name=name, be=be[order], counts=counts[order],
                       meta={"origin": "PHI spe", "legacy_warning":
                             "旧单谱 API：无有效 PHI descriptor，按尾部 float32 兼容读取；单位与结构未经验证"})
    if hv:
        region.meta["hv"] = hv
    return region


def _legacy_payload(raw: bytes) -> bool:
    """Recognizable native tables never fall back after validation failure.

    The old explicit single-spectrum API accepts descriptor-free tails of any
    prefix length, as before. Its warning states that structure is unverified.
    """
    text, data = separate_header(raw)
    if re.search(r"^(?:SpatialAreaDef|SoftwareVersion):", text, re.MULTILINE):
        return False  # Native metadata requires native validation even if its table is damaged.
    if len(data) < 16:
        return True
    group, count, table_bytes, header_bytes = struct.unpack_from("<4I", data)
    recognized = group == 1 or header_bytes == 16 or (count > 0 and table_bytes == 96 * count)
    return not recognized


def read_spe(path: str | Path) -> XPSRegion:
    """Read exactly one spectrum; multi-region/frame files require read_phi."""
    path = Path(path)
    raw = path.read_bytes()
    text, _ = separate_header(raw)
    if len(_REG_DEF_RE.findall(text)) > 1:
        raise ValueError("PHI 文件包含多个谱区；请使用 read_phi 完整导入")
    _parse_header(text)
    if _legacy_payload(raw):
        return _legacy_read_spe(path)
    regions = _read_phi(path, allow_processed=True)
    if len(regions) != 1:
        raise ValueError(f"PHI 文件包含 {len(regions)} 条谱；请使用 read_phi 完整导入")
    return regions[0]


def _spectral_traces(header: PHIHeader, traces: list[PHITrace]) -> list[PHITrace]:
    count = len(header.regions)
    spectra = [trace for trace in traces if trace.words[4] == 1]
    if len(spectra) != count:
        raise ValueError("PHI 谱 descriptor 数量小于定义或存在额外谱，无法确认顺序/多位置映射")
    return spectra


def _validate_spectrum(header: PHIHeader, definition, trace: PHITrace) -> None:
    _validate_dimensions(header, trace)
    if trace.points != definition.points:
        raise ValueError(f"PHI {definition.name} 头与 descriptor 点数不一致")
    if header.cycles is not None and trace.frames != header.cycles:
        raise ValueError("PHI 存储帧数与 NoDPDataCyc 不一致，无法可靠绑定剖析循环")
    _validate_signal(trace)
    if trace.axis_labels[0] == "pnt" and definition.step * (definition.stop - definition.start) <= 0:
        raise ValueError("PHI 原始谱步长方向与能量端点不一致")


def _validate_signal(trace: PHITrace) -> None:
    if trace.unit not in {"c/s", "cps", "counts", "cnt", "cts"}:
        raise ValueError(f"PHI 谱强度单位不受支持: {trace.unit!r}")
    if trace.dtype not in {"f4", "f8"}:
        raise ValueError("PHI 谱 descriptor 必须存储浮点强度")


def _validate_dimensions(header: PHIHeader, trace: PHITrace) -> None:
    if trace.axis_labels[0] == "pnt":
        expected = "cyc" if header.cycles is not None else "sar"
        if trace.axis_labels[1] != expected:
            raise ValueError(f"PHI 第二维 {trace.axis_labels[1]!r} 与 {header.file_type} 不一致")


def _metadata(path: Path, header: PHIHeader, definition, trace: PHITrace,
              area: int, frame: int) -> dict:
    meta = {"origin": "PHI " + path.suffix.lower().lstrip("."),
            "canonical_orbital": definition.name, "phi_file_type": header.file_type,
            "phi_region_id": definition.identifier, "phi_area_id": area,
            "phi_frame_index": frame, "phi_trace": trace.metadata(),
            "source_axis": "binding", "source_energy_unit": "eV",
            "source_intensity_unit": trace.unit, "intensity_unit": trace.unit,
            "counts_unit": trace.unit, "scans": definition.scans,
            "intensity_conversion": "none; stored values retained",
            "source_axis_definition": {"start": definition.start, "stop": definition.stop,
                                       "step": definition.step, "points": definition.points},
            "phi_header": header.text, "scan_count": definition.scans,
            "sample_id": source_sample_key(path, f"area:{area}", f"frame:{_sample_frame(header, frame)}"),
            "group": f"位置 {area} · 帧 {frame + 1}"}
    if header.cycles is not None:
        meta.update(cycle_index=frame, group=f"位置 {area} · 剖析循环 {frame + 1}",
                    cycle_index_basis="zero-based stored order; not calibrated depth")
    if header.hv is not None:
        meta["hv"] = header.hv
    _axis_warning(meta, definition)
    return meta


def _axis_warning(meta: dict, definition) -> None:
    step_stop = definition.start + definition.step * (definition.points - 1)
    if not np.isclose(step_stop, definition.stop, rtol=1e-6, atol=5e-4):
        meta["axis_warning"] = "声明步长与端点不一致；沿用原导入契约按 start/stop/点数重建，未猜测校准"
        meta["step_implied_stop"] = step_stop


def _sample_frame(header: PHIHeader, frame: int) -> int:
    return 0 if len(header.areas) > 1 else frame


def _trace_areas(header: PHIHeader, trace: PHITrace, allow_processed: bool) -> list[int]:
    _validate_spatial_dimension(header, trace, allow_processed)
    if len(header.areas) == 1:
        return [header.areas[0]] * trace.frames
    if header.file_type != "SPECTRUM" or trace.axis_labels[1] != "sar":
        raise ValueError("PHI 多位置帧映射不受支持")
    return header.areas


def _validate_spatial_dimension(header: PHIHeader, trace: PHITrace, allow_processed: bool) -> None:
    if trace.axis_labels[0] != "pnt" and not _legacy_processed(header, trace, allow_processed):
        raise ValueError(f"PHI 未验证的谱维度 {trace.axis_labels}，不能可靠绑定能量与强度")
    if header.file_type == "SPECTRUM" and trace.frames != len(header.areas):
        raise ValueError("PHI 位置数量与 sar 存储帧数不一致")


def _legacy_processed(header: PHIHeader, trace: PHITrace, allowed: bool) -> bool:
    return (allowed and trace.axis_labels == ("pix", "pix") and
            len(header.areas) == trace.frames == 1 and len(header.regions) == 1)


def _definitions_by_trace(header: PHIHeader, spectra: list[PHITrace]) -> dict:
    definitions = {definition.identifier: definition for definition in header.regions}
    ids = [trace.words[3] for trace in spectra]
    if len(set(ids)) != len(ids) or set(ids) != set(definitions):
        raise ValueError("PHI descriptor 区域编号与头定义不一致")
    return definitions


def _regions(path: Path, header: PHIHeader, spectra: list[PHITrace], data: bytes,
             allow_processed: bool) -> list[XPSRegion]:
    result = []
    definitions = _definitions_by_trace(header, spectra)
    for trace in spectra:
        definition = definitions[trace.words[3]]
        _validate_spectrum(header, definition, trace)
        axis = np.linspace(definition.start, definition.stop, definition.points)
        for frame, area in enumerate(_trace_areas(header, trace, allow_processed)):
            meta = _metadata(path, header, definition, trace, area, frame)
            if trace.axis_labels[0] != "pnt":
                meta["legacy_warning"] = "旧单谱 API：处理后 pix 轴沿用头端点，轴方向需由原始测量确认"
            region = XPSRegion(definition.name, axis, frame_counts(data, trace, frame), meta)
            result.append(bind_source(region, path))
    return result


def read_phi(path: str | Path) -> list[XPSRegion]:
    """Read every PHI spectrum using validated offsets, precision and dimensions.

    Depth-profile cycles remain distinct samples. Auxiliary process traces are
    described once, on the first region; their meaning is not inferred as depth.
    """
    return _read_phi(Path(path), allow_processed=False)


def _read_phi(path: Path, allow_processed: bool) -> list[XPSRegion]:
    text, data = separate_header(path.read_bytes())
    header = parse_header(text)
    traces = parse_traces(data)
    spectra = _spectral_traces(header, traces)
    regions = _regions(path, header, spectra, data, allow_processed)
    regions[0].meta["phi_auxiliary_traces"] = [trace.metadata() for trace in traces if trace.words[4] != 1]
    regions[0].meta["phi_auxiliary_policy"] = "Preserved descriptors; values remain in source file; no inferred depth"
    return regions


def read_spe_dir(path: str | Path) -> list[XPSRegion]:
    """递归导入目录下全部 .spe（同名加位置前缀，按文件名排序）。"""
    path = Path(path)
    files = sorted(p for p in path.rglob("*") if p.suffix.lower() == ".spe")
    if not files:
        raise ValueError(f"目录 {path} 中没有 .spe 文件")
    regions: list[XPSRegion] = []
    for f in files:
        try:
            region = read_spe(f)
        except ValueError as exc:
            if "缺少 EOFH" in str(exc):
                raise
            continue  # 个别损坏/异常区域跳过（目录批量导入容错）
        region.name = f"{f.stem.split('.')[0]}·{region.name}"
        regions.append(region)
    return regions
