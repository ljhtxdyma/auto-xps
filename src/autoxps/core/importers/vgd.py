"""Thermo Avantage 原生 ``.VGD`` 谱图导入器（OLE2 复合文档，赛默飞 EscaLab/K-Alpha）。

当前支持41个真实样例互证的单维结构：
- ``VGData``      float64 原始强度数组；未声明单位时不猜测 counts/CPS
- ``VGDataAxes``  int32 头（标志, 1, 0, n-1, 1, 0或n）
- ``VGSpaceAxes`` ``[26B 前缀][int32 点数][f64 起始动能 eV][f64 步长 eV][5B 尾]``

结合能轴 = ``hv − (起始动能 + 步长·索引)``；源能量读取已验证的 typed 属性。
未知轴/多维布局拒绝；缺失源字段时保留旧回退，并明确记录不确定性。

目录导入时，区域名带位置前缀（如 ``P4·Cu2p``），位置取自纯数字祖先目录
（Avantage 的 Depth/Position 序号），避免同名区域相互覆盖。
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import olefile

from autoxps.core.model import XPSRegion
from autoxps.core.importers.vgd_properties import source_metadata

HV_AL_KA = 1486.6  # eV，回退值（单色 Al Kα）
HV_MG_KA = 1253.6  # eV，回退值（Mg Kα）

_SCAN_SUFFIX = " Scan"


def read_vgd_file(path: str | Path, hv: float | None = None) -> XPSRegion:
    """读取单个 ``.VGD``，返回结合能升序的区域。

    仅接受已验证的单维 KE/eV 布局；光源来自已验证的 typed 属性。
    缺失光源字段时保留 1486.6 eV 兼容回退，并记录导入警告。
    """
    path = Path(path)
    try:
        ole = olefile.OleFileIO(str(path))
    except OSError as exc:
        raise ValueError(f"{path.name} 不是有效的 VGD/OLE2 文件: {exc}") from exc
    try:
        data = ole.openstream("VGData").read()
        axes = ole.openstream("VGSpaceAxes").read()
        data_axes = ole.openstream("VGDataAxes").read()
        metadata = source_metadata(ole, hv, HV_AL_KA)
    except OSError as exc:
        raise ValueError(f"{path.name} 缺少或损坏 VGD 必需流: {exc}") from exc
    finally:
        ole.close()
    counts = _decode_counts(data)
    n_axes, start_ke, step = _decode_space_axes(axes)
    if n_axes != len(counts):
        raise ValueError(
            f"{path.name} 轴点数 {n_axes} 与数据点数 {len(counts)} 不一致"
        )
    _validate_data_axes(data_axes, n_axes)
    be = metadata["hv"] - (start_ke + step * np.arange(len(counts), dtype=float))
    name = path.stem
    if name.endswith(_SCAN_SUFFIX):
        name = name[: -len(_SCAN_SUFFIX)]
    return XPSRegion(
        name=name,
        be=be,
        counts=counts.astype(float),
        meta=_metadata(metadata, path),
    )


def _decode_counts(data: bytes) -> np.ndarray:
    if len(data) % 8 or len(data) < 16:
        raise ValueError("VGD 数据点不足或强度流长度不完整")
    return np.frombuffer(data, dtype="<f8")


def _metadata(source: dict, path: Path) -> dict:
    meta = {"origin": "Thermo VGD", "source": str(path), "original_axis": "Kinetic Energy",
            "energy_unit": "eV", "counts_unit": "未声明", **source}
    warnings = list(meta.get("import_warnings", []))
    warnings.append("文件未声明可确认的强度单位，已保留原始强度数值，未进行计数率换算。")
    meta["import_warnings"] = warnings
    return meta


def _validate_data_axes(axes: bytes, n: int) -> None:
    if len(axes) != 24:
        raise ValueError("VGD 多维或未知数据轴布局不受支持，请导出单谱 BE/eV 数据")
    flag, dimensions, start, end, space_axes, marker = struct.unpack("<6i", axes)
    if (flag, dimensions, start, end, space_axes) != (0x20000, 1, 0, n - 1, 1):
        raise ValueError("VGD 数据轴维度或点数与单谱布局不一致")
    if marker not in (0, n):
        raise ValueError("VGD 数据轴尾标记不受支持")


def _scan_source_energy(ole: "olefile.OleFileIO") -> float:
    """在小属性流里按 float32 扫描 X 射线源能量（先 Al 1480-1490，再 Mg 1250-1260）。

    解码约定与独立实现 vgd_reader（Zenodo 18106861）一致：交叉验证于
    第三方 Ni2p Scan.VGD，两者计数逐点相同、能量轴一致。
    """
    streams = _small_property_streams(ole)
    for lo, hi in ((1480.0, 1490.0), (1250.0, 1260.0)):  # Al 优先，其次 Mg
        val = _scan_float32_in(streams, lo, hi)
        if val is not None:
            return val
    return HV_AL_KA


def _small_property_streams(ole: "olefile.OleFileIO") -> list[bytes]:
    """收集 VG 数据流之外的小属性流（扫描源能量用）。"""
    streams: list[bytes] = []
    for entry in ole.listdir():
        name = "/".join(entry)
        if any(s in name for s in ("VGData", "VGSpaceAxes", "AuditTrail")):
            continue
        try:
            if ole.get_size(name) <= 20000:
                streams.append(ole.openstream(name).read())
        except OSError:
            continue
    return streams


def _scan_float32_in(streams: list[bytes], lo: float, hi: float) -> float | None:
    """按 4 字节对齐扫描 float32，返回第一个落在 (lo, hi) 的值。"""
    for blob in streams:
        for i in range(0, len(blob) - 3, 4):  # i+4 <= len，含末尾对齐 float
            val = struct.unpack_from("<f", blob, i)[0]
            if lo < val < hi:
                return float(val)
    return None


def _decode_space_axes(axes: bytes) -> tuple[int, float, float]:
    """从 VGSpaceAxes 提取 (点数, 起始动能 eV, 步长 eV)。"""
    prefix = bytes.fromhex("0000020001000000020000000000020000000000020000000000")
    if len(axes) != 51 or axes[:26] != prefix or axes[46:] != b"\x01\x01\x00\x00\x00":
        raise ValueError("VGD 多维或未知空间轴布局不受支持，请导出单谱 BE/eV 数据")
    n = struct.unpack_from("<i", axes, 26)[0]
    start_ke = struct.unpack_from("<d", axes, 30)[0]
    step = struct.unpack_from("<d", axes, 38)[0]
    if n <= 0 or not 0 < abs(step) < 10 or not 0 < start_ke < 2000:
        raise ValueError(
            f"VGSpaceAxes 数值异常: n={n}, start_ke={start_ke}, step={step}"
        )
    return n, start_ke, step


def read_vgd_dir(path: str | Path, hv: float | None = None) -> list[XPSRegion]:
    """递归导入目录下全部 ``.VGD``（按路径排序），区域名带位置前缀。"""
    path = Path(path)
    files = sorted(p for p in path.rglob("*") if p.suffix.lower() == ".vgd")
    if not files:
        raise ValueError(f"目录 {path} 中没有 .VGD 文件")
    regions: list[XPSRegion] = []
    for f in files:
        region = read_vgd_file(f, hv=hv)
        pos = _position_prefix(f)
        if pos:
            region.name = f"{pos}·{region.name}"
        regions.append(region)
    return regions


_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


def read_vgx(path: str | Path) -> list[XPSRegion]:
    """导入 Avantage 工程文件（.VGX）。

    实测 VGX 本体仅含实验树元数据（~50KB 的 OLE2 小流，无谱图计数数组），
    谱图数据在工程同目录树的 ``.VGD`` 文件中——等效 Avantage 双击打开工程：
    校验 OLE2 魔数后递归收割同目录全部 VGD（区域名带 P<n> 位置前缀）。
    """
    path = Path(path)
    if path.read_bytes()[:8] != _OLE_MAGIC:
        raise ValueError(f"{path.name} 不是有效的 Avantage 工程文件（OLE2）")
    return read_vgd_dir(path.parent)


def _position_prefix(path: Path) -> str | None:
    """取最近的纯数字祖先目录名（Avantage 位置/深度序号）→ ``P<n>``。"""
    for part in reversed(path.parts[:-1]):
        if part.isdigit():
            return f"P{part}"
    return None
