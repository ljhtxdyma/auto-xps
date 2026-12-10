"""结果的显示尺度与解释；采样离散程度不冒充精修置信区间。"""
from __future__ import annotations

import numpy as np

from autoxps.core.processing import processing_notes

RAW_REFERENCE_BASIS = "raw_reference"
PEAK_REFERENCE_BASIS = "peak_normalized_reference"

UNCERTAINTY_NOTE = "CNN 采样标准差来自 MC-Dropout；不是精修置信区间，尚未做外部覆盖率校准。"
SCOPE_NOTE = "CNN 与新版精修给出原参考谱混合系数，依赖参考谱强度尺度；不等同于原子含量或质量分数。R² 仅衡量曲线拟合。"
VALIDATION_NOTE = "实测混合谱验证仍有未达标案例；高 R² 不能证明物相解释正确，结果需人工复核。"


def refined_fraction_basis(refined) -> str:
    """缺失基准字段的历史结果一律保留旧含义，不能推定为新版。"""
    basis = getattr(refined, "fraction_basis", PEAK_REFERENCE_BASIS)
    if basis not in (RAW_REFERENCE_BASIS, PEAK_REFERENCE_BASIS):
        raise ValueError("未知精修系数基准")
    return basis


def refined_fraction_label(refined) -> str:
    if refined is None:
        return "精修系数"
    if refined_fraction_basis(refined) == RAW_REFERENCE_BASIS:
        return "精修原参考系数"
    return "精修旧峰归一权重"


def comparable_fraction_gap(result: dict) -> float | None:
    """只有原参考系数可与 CNN 比较；旧值保留显示但不产生伪差异。"""
    refined = result.get("refined")
    if refined is None or refined_fraction_basis(refined) != RAW_REFERENCE_BASIS:
        return None
    if result.get("fractions") is None:
        return None
    return float(np.max(np.abs(np.asarray(result["fractions"]) - aligned_refined_fractions(result))))


def model_counts_scale(region, refined) -> float:
    """精修曲线以重采样峰高归一，保留其真实计数尺度（兼容旧结果）。"""
    peak = getattr(refined, "normalization_peak", None)
    return float(region.counts.max() if peak is None else peak)


def aligned_refined_fractions(result: dict):
    """按 CNN 表格的相名排列精修值，避免相顺序不同导致错配。"""
    refined = result.get("refined")
    if refined is None:
        return None
    phases = list(result["phases"])
    names = list(getattr(refined, "phases", phases))
    if len(set(names)) != len(names) or len(set(phases)) != len(phases):
        raise ValueError("分析结果含重复相名")
    if set(names) != set(phases):
        raise ValueError("CNN 与精修相集不一致")
    values = dict(zip(names, refined.fractions, strict=True))
    return np.array([values[phase] for phase in phases], dtype=float)


def analysis_notes(result: dict) -> str:
    notes = [UNCERTAINTY_NOTE, SCOPE_NOTE, VALIDATION_NOTE]
    refined = result.get("refined")
    if refined is None:
        notes.append(_missing_refinement_note(result))
    else:
        notes.extend(_fit_notes(result, refined))
        notes.append(diagnostics_notes(refined))
    notes.append(processing_notes(result))
    if any("Cu" in phase for phase in result.get("phases", [])):
        notes.append("Cu⁰ / Cu⁺ 的 2p 谱重叠，判定需结合 Cu LMM 俄歇信息。")
    identifiability = identifiability_note_for_phases(result.get("phases", []))
    if identifiability:
        notes.append(identifiability)
    return "\n".join(notes)


# (族名, 参考库目录, 相名列表)。匹配时用 sorted(相名) 作键，与结果中的相顺序无关；
# 相名在三个公开参考库中唯一。不手写排序后的元组，避免键序笔误。
_IDENTIFIABILITY_FAMILIES: list[tuple[str, str, tuple[str, ...]]] = [
    ("Co2p", "references", ("Co metal", "CoO", "Co3O4")),
    ("Cu2p", "references-cu2p", ("Cu metal", "Cu2O", "CuO")),
    ("Fe2p", "references-fe2p", ("Fe metal", "Fe2O3", "Fe3O4", "FeO")),
]
_IDENTIFIABILITY_BY_PHASES = {
    tuple(sorted(phases)): (family, folder) for family, folder, phases in _IDENTIFIABILITY_FAMILIES
}


def identifiability_note_for_phases(phases: list[str]) -> str | None:
    """按相名匹配公开参考库并返回可辨识性说明；无法匹配时返回 None。

    纯几何计算、无副作用；旧会话结果同样适用。不向结果字典写入对象，
    保持会话可序列化。参考库缺失（如裁剪安装）或参考谱数据异常时静默
    返回 None——诊断说明绝不能让结果展示/报告主流程失败，故此处不枚举
    异常类型（枚举必然不全）；三条公开参考库的正常路径由测试锁定。
    """
    from autoxps.core.identifiability import identifiability_note, measure_identifiability
    from autoxps.knowledge.library import ReferenceLibrary
    from autoxps.paths import data_path

    if not phases:
        return None
    family = _IDENTIFIABILITY_BY_PHASES.get(tuple(sorted(phases)))
    if family is None:
        return None
    try:
        library = ReferenceLibrary.load(data_path(family[1]))
        report = measure_identifiability(library.matrix(), library.phase_names)
        return identifiability_note(report, family[0])
    except Exception:  # noqa: BLE001 —— 契约见上：宁缺说明，不拖垮主流程
        return None


def _fit_notes(result, refined) -> list[str]:
    notes = [refined_fraction_label(refined) + "。"]
    if refined.r_squared < 0.95:
        notes.append("拟合不足（R² < 0.95）：请复核能量窗口、谱形与参考库适用性。")
    if result.get("fractions") is None:
        notes.append("未提供 CNN 估计；当前仅有精修结果，不比较 CNN 与精修差值。")
        return notes
    gap = comparable_fraction_gap(result)
    if gap is None:
        notes.append("历史结果使用逐相峰归一权重，原数字已保留；与 CNN 基准不同，暂不比较差值，请重新分析。")
    elif gap > 0.20:
        notes.append(f"CNN 与精修的最大分数差为 {gap:.0%}，建议人工复核。")
    return notes


def _missing_refinement_note(result: dict) -> str:
    if result.get("fractions") is None:
        return "尚无 CNN 估计或精修结果；未记录本次诊断，重新分析可生成。"
    return "精修未得到结果；当前仅有 CNN 估计，未记录本次诊断，重新分析可生成。"


def diagnostics_notes(refined) -> str:
    """只解释本次保存的描述性诊断，不从历史曲线猜测优化约束。"""
    diagnostics = getattr(refined, "diagnostics", None)
    if diagnostics is None:
        return "未记录本次诊断；重新分析可生成。"
    notes = [
        f"实际拟合点数：{diagnostics.n_points}；峰高归一残差 RMSE："
        f"{diagnostics.residual_rmse:.6g}；残差 lag-1 相关："
        f"{_diagnostic_number(diagnostics.residual_lag1)}；Durbin–Watson："
        f"{_diagnostic_number(diagnostics.durbin_watson)}。",
        "残差统计为描述性指标，不是显著性检验或精修置信区间；重采样可能引入残差自相关。",
    ]
    if diagnostics.bound_hits:
        notes.extend(_bound_hit_note(hit) for hit in diagnostics.bound_hits)
    else:
        notes.append("在记录容差内未接近所检查参数的边界；此信息不代表模型正确。")
    return "\n".join(notes)


def _diagnostic_number(value: float | None) -> str:
    return "未定义" if value is None else f"{value:.6g}"


def _bound_hit_note(hit) -> str:
    labels = {
        "shift_eV": "能量漂移 (eV)", "sigma_eV": "附加展宽 FWHM (eV)",
        "amplitude": "幅度", "bg0": "常数背景 bg0", "bg1": "线性背景 bg1",
    }
    side = "下限" if hit.side == "lower" else "上限"
    note = (f"参数边界记录（仅供参考）：{labels[hit.parameter]}接近{side}；"
            f"值={hit.value:.6g}，约束=[{hit.lower:.6g}, {hit.upper:.6g}]，"
            f"容差={hit.tolerance:.6g}。")
    if hit.parameter in ("sigma_eV", "bg0") and hit.side == "lower" and hit.lower == 0:
        return note + "零附加展宽或零常数背景可为有效解，本条不代表拟合失败。"
    return note + "建议结合当前能量窗口与模型复核；接近边界本身不是通过或失败判据。"
