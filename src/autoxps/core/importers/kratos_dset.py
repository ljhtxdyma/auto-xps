"""Finite native support for verified Kratos Vision DSET major-2 XPS spectra."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from autoxps.core.context import bind_source, source_sample_key
from autoxps.core.importers.kratos_dset_binary import DSETObject, parse_dset
from autoxps.core.importers.kratos_dset_schema import ENERGY_REFERENCES
from autoxps.core.model import XPSRegion

_REQUIRED = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 37, 99, 3011}


def _validate_spectrum(obj: DSETObject) -> dict:
    values = obj.values
    missing = _REQUIRED - values.keys()
    if missing:
        raise ValueError(f"DSET 谱对象缺少必要字段: {sorted(missing)}")
    if values[1] != 3 or values[2] != 0:
        raise ValueError("DSET 仅支持已验证的普通 XPS spectrum 采集")
    if values[6] != "eV" or values[8] != "Intensity":
        raise ValueError("DSET 能量单位/强度标签不受支持")
    if values[9].lower() not in {"counts", "cps", "counts/s", "c/s"}:
        raise ValueError("DSET 强度单位不受支持")
    _validate_sampling(values)
    return values


def _validate_sampling(values: dict) -> None:
    if len(values[12]) < 2 or values[3011] != len(values[12]) - 1:
        raise ValueError("DSET 强度点数与声明扫描步数不一致")
    if values[4] == 0 or values[7] <= 0 or values[99] <= 0:
        raise ValueError("DSET 步长、驻留时间或扫描次数无效")
    if not values[37].strip():
        raise ValueError("DSET 采集名称为空")


def _source(values: dict) -> tuple[str, float | None]:
    reference = values.get(3080)
    if reference is None:
        return "unspecified", None
    if reference not in ENERGY_REFERENCES:
        raise ValueError(f"DSET 未知光源/能量参考枚举 {reference}")
    name, energy = ENERGY_REFERENCES[reference]
    return name, energy if energy > 0 else None


def _energy(values: dict, hv: float | None) -> tuple[np.ndarray, str]:
    axis = values[3] + np.arange(len(values[12])) * values[4]
    label = values[5].strip().casefold()
    if label == "binding energy":
        return axis, "binding"
    if label != "kinetic energy":
        raise ValueError(f"DSET 不支持或不明确的能量轴标签: {values[5]!r}")
    if hv is None:
        raise ValueError("DSET 动能谱缺少有效光源能量，不能转换结合能")
    return hv - axis, "kinetic"


def _transmission(values: dict) -> dict | None:
    if 5587 not in values:
        return None
    energy, transmission = np.asarray(values[5615]), np.asarray(values[5616])
    if len(energy) < 2 or len(energy) != len(transmission):
        raise ValueError("DSET 传输函数点数不一致/不足")
    if not np.all(np.diff(energy) > 0) or np.any(transmission <= 0):
        raise ValueError("DSET 传输函数轴或数值无效")
    return {"kinetic_energy_eV": energy.tolist(), "values": transmission.tolist(),
            "applied": False, "policy": "stored values retained; no transmission correction"}


def _orbital(values: dict, name: str) -> dict:
    declared = str(values.get(3113, "")) + str(values.get(3114, ""))
    if declared and name.replace(" ", "").casefold() == declared.replace(" ", "").casefold():
        return {"canonical_orbital": declared}
    result = {"canonical_orbital": name}
    if declared:
        result["import_warning"] = (f"采集名称 {name!r} 与声明轨道 {declared!r} 不同；"
                                    "保留原采集名称，未据此推断轨道")
    return result


def _metadata(path: Path, obj: DSETObject, header: dict, axis_type: str) -> dict:
    values = obj.values
    unit = values[9]
    return {"origin": "Kratos Vision DSET", "reader": "autoxps.kratos_dset.major2.limited-v1",
            "source_axis": axis_type, "source_energy_unit": values[6],
            "source_intensity_unit": unit, "intensity_unit": unit, "counts_unit": unit,
            "dwell_time": values[7], "dwell_time_s": values[7],
            "scans": values[99], "scan_count": values[99],
            "intensity_conversion": "none; stored values retained",
            "source_axis_definition": {"start": values[3], "step": values[4],
                                       "points": len(values[12])},
            "kratos_header": header, "kratos_object": obj.metadata(),
            "kratos_object_id": obj.identifier, "kratos_directory_name": obj.name,
            "group": f"DSET 对象 {obj.identifier}",
            "sample_id": source_sample_key(path, f"dset-object:{obj.identifier}"),
            "identity_warning": "DSET 样本层级未经验证；按对象隔离，未推断跨对象样本关系"}


def _region(path: Path, obj: DSETObject, header: dict) -> XPSRegion:
    values = _validate_spectrum(obj)
    source, hv = _source(values)
    energy, axis_type = _energy(values, hv)
    metadata = _metadata(path, obj, header, axis_type)
    metadata.update(_orbital(values, values[37]))
    metadata["excitation_source"] = source
    if hv is not None:
        metadata["hv"] = hv
    transmission = _transmission(values)
    if transmission is not None:
        metadata["transmission_function"] = transmission
    region = XPSRegion(values[37], energy, values[12], metadata)
    return bind_source(region, path)


def _auxiliary(obj: DSETObject) -> dict:
    if set(obj.fields) != {37, 38, 3013, 3279} or obj.values[38] != 10:
        raise ValueError("DSET 非谱对象不属于已验证的 Time Delay 布局")
    return obj.metadata()


def read_dset(path: str | Path) -> list[XPSRegion]:
    """Read every verified ordinary spectrum; preserve counts and object identity.

    Only the public major-2 ordinary-spectrum layout is validated. Unknown
    fields, versions, flags, split blocks, linked directories and hierarchy fail.
    """
    path = Path(path)
    header, objects = parse_dset(path.read_bytes())
    regions, auxiliary = [], []
    for obj in objects:
        if obj.flags == (3, 69):
            regions.append(_region(path, obj, header))
        elif obj.flags == (160, 6):
            auxiliary.append(_auxiliary(obj))
        else:
            raise ValueError(f"DSET 对象采集标志尚未验证: {obj.flags}")
    if not regions:
        raise ValueError("DSET 文件中没有受支持的 XPS 谱")
    regions[0].meta["kratos_auxiliary_objects"] = auxiliary
    return regions
