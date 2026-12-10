"""迭代卷积气相散射（inelasticscattering Algorithm1 的重实现，MIT 来源）。

每轮：``new = conv(I, p·L̂)[:N]·norm + I·(1-p)``，其中 L̂ 为归一化损失函数。
物理：电子以概率 p 经历一次非弹性损失事件，损失谱形状由 L̂ 给出，
散射分量强度按角度接收因子 norm 衰减。
注：isc 原实现按动能升序轴翻转折积核；本包统一结合能升序，
损失使电子出现在更高结合能（更高索引），故核不翻转、取卷积前 N 点。
"""
from __future__ import annotations

import numpy as np


def scatter_iterative(
    counts: np.ndarray,
    loss: np.ndarray,
    inelastic_prob: float,
    n_events: int,
    norm_factor: float = 1.0,
) -> np.ndarray:
    """对谱施加 n_events 轮散射。

    counts          升序 BE 谱（强度）
    loss            能量损失函数（与谱同步长，自 0 起；将内部归一化）
    inelastic_prob  单轮散射概率 p ∈ (0,1)
    n_events        迭代轮数 ≥ 1
    norm_factor     散射分量角度衰减因子
    """
    if not 0.0 < inelastic_prob < 1.0:
        raise ValueError("inelastic_prob 必须在 (0,1)")
    if n_events < 1:
        raise ValueError("n_events 至少为 1")
    kernel = (loss / loss.sum()) * inelastic_prob
    return _scatter_loop(counts.astype(float), kernel, inelastic_prob, n_events, norm_factor)


def _scatter_loop(
    current: np.ndarray,
    kernel: np.ndarray,
    p: float,
    n_events: int,
    norm: float,
) -> np.ndarray:
    n = len(current)
    for _ in range(n_events):
        scattered = np.convolve(current, kernel, mode="full")[:n] * norm
        current = scattered + current * (1.0 - p)
    return current
