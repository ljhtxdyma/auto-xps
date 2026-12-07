"""背景模型（公开公式实现，非 KherveFitting 代码）。

坐标约定：升序结合能轴。非弹性损失使背景随结合能升高（索引增大方向）
逐步积累 —— 与 Tougaard/Shirley 物理一致。
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid


def shirley_background(counts: np.ndarray, step: float, n_iter: int = 12) -> np.ndarray:
    """迭代 Shirley 背景。

    每轮 S(E) = k·∫_{E_min}^{E}(y - S)，k 归一使最右端背景贴上观测平台。
    """
    y = counts.astype(float)
    offset = float(np.min(y[: max(5, len(y) // 50)]))  # 低 BE 端原始底
    y_hi = float(np.mean(y[-max(5, len(y) // 100):]))  # 高 BE 端平台
    total_step = max(y_hi - offset, 1e-12)
    s = np.zeros_like(y)
    for _ in range(n_iter):
        integrand = np.clip((y - offset) - s, 0.0, None)
        cumulative = np.concatenate(
            [[0.0], cumulative_trapezoid(integrand, dx=step)]
        )
        area = cumulative[-1]
        if area <= 1e-12:
            break
        s = (total_step * cumulative) / area
    return offset + s
