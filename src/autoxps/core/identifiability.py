"""参考混合可辨识性诊断：相分数能否被参考谱唯一确定。

科学动机（本机 Fe 2p 纯相标样实测，2026-12-01）：Fe₃O₄ 与 FeO 参考谱
Pearson 相关 0.988、Fe₂O₃ 与二者 0.89~0.93，矩阵条件数 52（Co 17.8、
Cu 11.2）。Fe 纯相标样被系统性拆成混合物（FeO→0.37/0.44，Fe₂O₃→
0.56/0.43），这是参考谱近乎共线导致的不可辨识，不是训练不足。

本模块只测量参考谱本身的几何性质，不读取实测数据、不判断模型对错，
也不提供通用通过阈值；输出为描述性指标供界面与报告解释相分数可信度。

实现约束：本模块的每个字面量与分支都必须可被测试观测。仓库质量门的
变异阶段要求全部变异体被断言击杀，"只防浮点越界"的裁剪、不可达的
防御分支、事后重复置零等代码在数学上不可观测，会永久存活，故不写入。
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

    ``weakest_phases`` 为最小奇异值对应**左**奇异向量（相系数空间）中
    载荷最大的两个相，按载荷降序；``condition_number`` 为最大/最小奇异值。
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
    秩小于相数时（参考谱线性相关，或能量点少于相数）条件数为 ``inf``；
    单相库无相似对，相关与最弱方向为 ``None``。
    """
    values = _normalized_matrix(matrix)
    if len(phase_names) != values.shape[0]:
        raise ValueError("phase_names length must match matrix rows")
    if len(set(phase_names)) != len(phase_names):
        raise ValueError("phase_names must be unique")
    u, singular, _ = np.linalg.svd(values, full_matrices=False)
    largest = float(singular[0])
    rank = int(np.sum(singular > largest * 1e-10))
    if rank < values.shape[0]:
        # SVD 只给出 min(相数, 能量点数) 个奇异值：能量点少于相数时，多出的相
        # 没有唯一系数，却不会有"约为 0 的奇异值"来暴露这一点。它与参考谱
        # 线性相关同属相分数不唯一，条件数一律按 inf，与秩亏说明保持一致。
        condition = float("inf")
    else:
        condition = largest / float(singular[-1])
    if values.shape[0] < 2:
        return IdentifiabilityReport(values.shape[0], rank, condition, None, None, None)
    corr = _pairwise_correlations(values)
    pair, weakest = _most_redundant(values, phase_names, corr)
    weakest_phases = _weakest_direction(u, phase_names)
    return IdentifiabilityReport(
        values.shape[0], rank, condition, pair, weakest_phases, weakest
    )


def _pairwise_correlations(values: np.ndarray) -> np.ndarray:
    """行间 Pearson 相关；常数行与任何行的相关恒为 0，不产生 NaN。

    常数行去均值后是零向量，其"单位向量"取零向量：它与任何行的内积
    恰为 0，这正是"常数行与任何行不相关"的定义，无需事后再置零。
    结果可能因舍入略超出 ±1（量级 1e-16）：对用户只按 ``.4f`` 显示，
    选最相似对时的并列由 ``_most_redundant`` 的容差处理，故不作裁剪。
    """
    centered = values - values.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    unit = np.divide(centered, norms[:, None], out=np.zeros_like(centered),
                     where=norms[:, None] > 0)
    return unit @ unit.T


def _most_redundant(values, names, corr):
    """|相关| 最大的一对；其带符号相关作为最弱成对相关返回。

    比较带 1e-12 容差：数学上并列的相关（重复参考谱之间、仅两个能量点
    时所有对都是 ±1）相差不过 1e-16 的舍入噪声，严格比较会随机选出不同
    的对；带容差后并列统一取遍历顺序最前的一对，结果与平台无关。
    """
    n = values.shape[0]
    best = None
    for i in range(n):
        for j in range(i + 1, n):
            c = float(corr[i, j])
            if best is None or abs(c) > abs(best[2]) + 1e-12:
                best = (i, j, c)
    if best is None:
        return None, None
    i, j, c = best
    return PairwiseRedundancy(names[i], names[j], c), c


def _weakest_direction(u, names):
    """相系数空间中最弱奇异方向上载荷最大的两个相，按载荷降序。

    右奇异向量 v 位于能量轴空间，与相无关；相系数的弱方向由**左**奇异
    向量 u 给出：沿 u 的某一列同时改变各相系数，谱形变化最小
    （‖Δ谱‖ = σ·‖u‖）。|u| 大的相即"互相补偿仍能拟合同一谱"的相。
    秩亏时 σ=0，u 的对应列张成零空间，|u| 直接指出可互相线性替代的相。
    真实 Fe 2p 库实测该方向为 Fe3O4 0.748 / FeO 0.628，与两者参考谱
    相关 0.988 一致。

    调用方保证至少两相（单相库在 ``measure_identifiability`` 提前返回），
    故 ``order`` 至少两项，直接取前两项。稳定排序使载荷并列时（如两相库
    的 0.707/0.707）序号小的相排前，说明文本与平台无关。
    """
    loadings = np.abs(u[:, -1])
    order = np.argsort(-loadings, kind="stable")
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
