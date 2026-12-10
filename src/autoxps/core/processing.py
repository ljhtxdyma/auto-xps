"""变换链记录：一次分析对谱实际做了什么，按当时的量记录，随分析结果保存。

CNN 与精修共用前两步：
1. 实测谱线性插值到模型网格，实测范围之外填 0；
2. 按重采样后的峰高归一。
之后 CNN 取若干次 MC-Dropout 采样的均值；精修以 CNN 分数为初值，只在落在实测窗口内的
网格点上拟合，各参数有固定上下界。解析器选项取自导入时写进区域元数据的标量项。

记录只描述过程，不参与任何计算，也不改变任何数值结果。旧结果没有记录时不补造。
"""
from __future__ import annotations

import numpy as np

from autoxps.core.fit_diagnostics import BOUND_PARAMETERS
from autoxps.core.model import XPSRegion

MC_SAMPLES = 20  # 界面分析的 MC-Dropout 采样次数
MAX_SHIFT_EV = 3.0  # 界面精修允许的整体能量漂移范围（±eV）
RECORD_VERSION = 1
# 由应用而不是解析器写入的元数据：来源、样本身份和指纹不属于解析器选项。
_MANAGED_KEYS = frozenset({"source", "source_path", "import_source", "sample_id", "source_sha256", "source_bytes"})
_SCALARS = (str, bool, int, float)
_PARSER_LABELS = {
    "origin": "来源", "original_axis": "原能量轴", "source_axis": "原能量轴",
    "energy_unit": "能量单位", "source_energy_unit": "原能量单位", "counts_unit": "强度单位",
    "source_intensity_unit": "原强度单位", "intensity_unit": "强度单位", "scans": "扫描次数",
    "hv": "光源能量 (eV)", "hv_source": "光源能量来源", "dwell_time_s": "驻留时间 (s)",
    "axis_warning": "能量轴提示", "step_implied_stop": "步长推算终点", "legacy_warning": "兼容提示",
    "vamas_mode": "VAMAS 模式", "group": "分组", "position": "位置",
}


def _span(axis) -> dict:
    return {"start_eV": float(axis[0]), "stop_eV": float(axis[-1]), "points": int(len(axis))}


def _parser_options(region: XPSRegion) -> dict:
    """解析器写下的标量选项；嵌套的辅助数据不是选项，不复制进每条分析结果。"""
    return {key: value for key, value in region.meta.items()
            if key not in _MANAGED_KEYS and (value is None or isinstance(value, _SCALARS))}


def _refinement_settings(n_phases: int, max_shift: float, initial: str) -> dict:
    from autoxps.fit.refine import _build_params

    params = _build_params(n_phases, None, max_shift)  # 与精修同一个来源，范围不会与实际不符
    bounds = {name: [float(params[name].min), float(params[name].max)] for name in BOUND_PARAMETERS}
    return {"max_shift_eV": float(max_shift), "initial": initial, "bounds": bounds}


def processing_record(
    region: XPSRegion, grid, *, refined=None, mc_samples: int = MC_SAMPLES,
    max_shift: float = MAX_SHIFT_EV, initial: str = "cnn",
) -> dict:
    """本次分析实际使用的模型网格、实测窗口、归一化峰高和精修设置。"""
    grid = np.asarray(grid, dtype=float)
    peak = float(region.resample_onto(grid).counts.max())
    overlap = int(np.count_nonzero((grid >= region.be[0]) & (grid <= region.be[-1])))
    record = {
        "version": RECORD_VERSION,
        "parser": _parser_options(region),
        "grid": {**_span(grid), "step_eV": float(grid[1] - grid[0])},
        "measured": _span(region.be),
        "overlap_points": overlap,
        "normalisation_peak": peak,
        "mc_samples": int(mc_samples),
        "refine": None,
    }
    if refined is not None:
        record["refine"] = _refinement_settings(len(refined.phases), max_shift, initial)
    return record


def _parser_text(parser: dict) -> str:
    name = parser.get("importer")
    options = [f"{_PARSER_LABELS.get(key, key)} {value}" for key, value in parser.items() if key != "importer"]
    head = f"{name} 解析" if name else "解析器未记录"
    return head + (f"（{'；'.join(options)}）" if options else "")


def _refine_text(record: dict) -> str:
    settings = record["refine"]
    bounds = settings["bounds"]
    span = {name: f"{bounds[name][0]:g}–{bounds[name][1]:g}" for name in BOUND_PARAMETERS}
    return (
        f"精修以 CNN 分数为初值，只在落在实测窗口内的 {record['overlap_points']} 个网格点上拟合"
        f"（整体漂移 ±{settings['max_shift_eV']:g} eV；附加展宽 FWHM {span['sigma_eV']} eV，"
        f"幅度 {span['amplitude']}，常数背景 {span['bg0']}，线性背景 {span['bg1']}；峰高归一单位）"
    )


def processing_notes(result: dict) -> str:
    """本次分析的变换链说明；旧结果没有记录时如实说明，不按今天的设置补写。"""
    record = result.get("processing")
    if record is None:
        return "未记录变换链；重新分析可生成。"
    grid, measured = record["grid"], record["measured"]
    steps = [
        _parser_text(record["parser"]),
        f"实测 {measured['start_eV']:.2f}–{measured['stop_eV']:.2f} eV（{measured['points']} 点）"
        f"线性插值到模型网格 {grid['start_eV']:.2f}–{grid['stop_eV']:.2f} eV"
        f"（步长 {grid['step_eV']:.4g} eV，{grid['points']} 点，实测范围之外填 0）",
        f"按重采样峰高 {record['normalisation_peak']:.6g} 归一",
        f"CNN 取 {record['mc_samples']} 次 MC-Dropout 采样的均值",
    ]
    if record["refine"] is not None:
        steps.append(_refine_text(record))
    head = "变换链：" + " → ".join(steps)  # 先存入变量：不加括号的连续加号，引擎只变异最外层
    return head + "。"


__all__ = ["MAX_SHIFT_EV", "MC_SAMPLES", "RECORD_VERSION", "processing_notes", "processing_record"]
