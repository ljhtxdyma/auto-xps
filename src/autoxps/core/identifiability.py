"""参考混合可辨识性诊断：相分数能否被参考谱唯一确定。

科学动机（本机 Fe 2p 纯相标样实测，2026-12-01）：Fe₃O₄ 与 FeO 参考谱
Pearson 相关 0.988、Fe₂O₃ 与二者 0.89~0.93，矩阵条件数 52（Co 17.8、
Cu 11.2）。Fe 纯相标样被系统性拆成混合物（FeO→0.37/0.44，Fe₂O₃→
0.56/0.43），这是参考谱近乎共线导致的不可辨识，不是训练不足。

本模块只测量参考谱本身的几何性质，不读取实测数据、不判断模型对错，
也不提供通用通过阈值；输出为描述性指标供界面与报告解释相分数可信度。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PairwiseRedundancy:
    """一对参考谱的冗余度（归一化 Pearson 相关及最相似的一对）。"""

    phase_a: str
    phase_b: str
    correlation: float


@dataclass(frozen=True)
class IdentifiabilityReport:
    """参考库可辨识性描述：秩、条件数、最冗余相似对与最弱方向。

    ``weakest_phases`` 为最小奇异值对应右奇异向量中权重最大的两个相，
    即扰动最容易被混淆的方向；``condition_number`` 为最大/最小奇异值。
    """

    n_phases: int
    rank: int
    condition_number: float
    most_redundant_pair: PairwiseRedundancy | None
    weakest_phases: tuple[str, str] | None
    weakest_pairwise_correlation: float | None


def _normalized_matrix(matrix: np.ndarray) -> np.ndarray:
    """每行（相）按峰值归一；全零行保持为零，不除以零。"""
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError("reference matrix must be a nonempty 2-D array")
    if not np.isfinite(values).all():
        raise ValueError("reference matrix must contain only finite values")
    peaks = np.max(np.abs(values), axis=1, keepdims=True)
    return np.divide(values, peaks, out=np.zeros_like(values), where=peaks > 0)


def measure_identifiability(matrix: np.ndarray, phase_names: list[str]) -> IdentifiabilityReport:
    """测量参考谱矩阵的可辨识性（纯几何，不涉及实测数据）。

    ``matrix`` 行=相、列=能量点（``ReferenceLibrary.matrix()`` 布局）。
    条件数在秩亏时为 ``inf``；单相库无相似对，相关与最弱方向为 ``None``。
    """
    values = _normalized_matrix(matrix)
    if len(phase_names) != values.shape[0]:
        raise ValueError("phase_names length must match matrix rows")
    if len(set(phase_names)) != len(phase_names):
        raise ValueError("phase_names must be unique")
    singular = np.linalg.svd(values, compute_uv=False)
    largest, smallest = float(singular[0]), float(singular[-1])
    rank = int(np.sum(singular > largest * 1e-10))
    condition = float("inf") if smallest <= largest * 1e-10 else largest / smallest
    if values.shape[0] < 2:
        return IdentifiabilityReport(values.shape[0], rank, condition, None, None, None)
    corr = _pairwise_correlations(values)
    pair, weakest = _most_redundant(values, phase_names, corr)
    weakest_phases = _weakest_direction(values, phase_names, singular)
    return IdentifiabilityReport(
        values.shape[0], rank, condition, pair, weakest_phases, weakest
    )


def _pairwise_correlations(values: np.ndarray) -> np.ndarray:
    """行间 Pearson 相关（常数行与任何行的相关按 0 处理，不产生 NaN）。"""
    centered = values - values.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    # 兜底除数的具体数值不可观测：零范数行随后被整体置零（变异 1.0→2.0 等价）
    safe = np.where(norms > 0, norms, 1.0)
    unit = centered / safe[:, None]
    corr = unit @ unit.T
    # 行、列两向都置零以保持矩阵对称；_most_redundant 只读上三角 (i<j)，
    # 行置零已足够，列置零是对称性冗余保护（单改列向不可观测，等价变异）
    corr[norms == 0, :] = 0.0
    corr[:, norms == 0] = 0.0
    # Pearson 数学上 ∈[-1,1]；clip 只防浮点越界，上界 1.0→2.0 不可观测（等价变异）
    return np.clip(corr, -1.0, 1.0)


def _most_redundant(values, names, corr):
    """|相关| 最大的一对；其带符号相关作为最弱成对相关返回。"""
    n = values.shape[0]
    best = None
    for i in range(n):
        for j in range(i + 1, n):
            c = float(corr[i, j])
            if best is None or abs(c) > abs(best[2]):
                best = (i, j, c)
    if best is None:
        return None, None
    i, j, c = best
    return PairwiseRedundancy(names[i], names[j], c), c


def _weakest_direction(values, names, singular):
    """相系数空间中最弱奇异方向上载荷最大的两个相。

    右奇异向量 v 位于能量轴空间，与相无关；相系数的弱方向由**左**奇异
    向量 u 给出：沿 u 方向同时改变各相系数，谱形变化最小（‖Δ谱‖ = σ·‖u‖）。
    |u| 大的相即"互相补偿仍能拟合同一谱"的相。秩亏时 σ=0，u 张成零空间，
    |u| 直接指出可互相线性替代的相。真实 Fe 2p 库实测该方向为
    Fe3O4 0.748 / FeO 0.628，与两者参考谱相关 0.988 一致。
    """
    u, _, _ = np.linalg.svd(values, full_matrices=False)
    loadings = np.abs(u[:, len(singular) - 1])
    order = np.argsort(loadings)[::-1][:2]
    # 单相库在 measure_identifiability 已提前返回，此处 len(order) 恒为 2；
    # 该守卫是不可达的防御代码（< 2 → > 2 不可观测，等价变异），保留以止损
    if len(order) < 2:
        return None
    return (names[int(order[0])], names[int(order[1])])


def identifiability_note(report: IdentifiabilityReport, family: str) -> str:
    """面向用户的解释文本；不给出通过/失败阈值，只描述几何性质。"""
    if report.n_phases < 2:
        return f"{family} 参考库仅含单一相，不存在相间可辨识性问题。"
    lines = [
        f"{family} 参考库可辨识性（描述性，非通过判据）：{report.n_phases} 相，"
        f"秩 {report.rank}，条件数 {report.condition_number:.3g}。",
    ]
    if report.most_redundant_pair is not None:
        p = report.most_redundant_pair
        lines.append(
            f"最相似参考对：{p.phase_a} 与 {p.phase_b}（归一化相关 {p.correlation:.4f}）；"
            "相关接近 1 表示两相参考谱形状近乎相同，其相对比例难以由谱形唯一确定。"
        )
    if report.weakest_phases is not None:
        lines.append(
            f"最弱可辨识方向主要涉及：{report.weakest_phases[0]} 与 {report.weakest_phases[1]}。"
        )
    if report.rank < report.n_phases:
        lines.append("参考谱矩阵秩亏：存在可由其他相线性组合表示的参考谱，相分数不唯一。")
    lines.append("条件数越大，参考谱间的微小差异越容易被噪声、背景和展宽掩盖；相分数应结合独立证据复核。")
    return "\n".join(lines)
