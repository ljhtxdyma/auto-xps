"""相分数采样与线性组合。"""
from __future__ import annotations

import numpy as np


def sample_fractions(rng: np.random.Generator, n_phases: int, grid: int = 10) -> np.ndarray:
    """在 1/grid 网格上采样单纯形分数（和为 1，支撑集随机）。

    采用多项式分布采样：把 10 份"质量"随机分给各相 → 天然落在 0.1 网格。
    """
    if n_phases < 1:
        raise ValueError("相数至少为 1")
    weights = rng.uniform(0.2, 1.0, size=n_phases)
    weights /= weights.sum()
    counts = rng.multinomial(grid, weights)
    return counts / grid


def combine(matrix: np.ndarray, fractions: np.ndarray) -> np.ndarray:
    """参考谱矩阵 (P,N) × 分数 (P,) → 组合谱 (N,)。"""
    if matrix.shape[0] != len(fractions):
        raise ValueError(f"矩阵相数 {matrix.shape[0]} 与分数长度 {len(fractions)} 不符")
    return matrix.T @ fractions
