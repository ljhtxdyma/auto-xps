"""气相散射损失函数构造。

物理定义改编自 Greiner 组 inelasticscattering（MIT）：``model/base_model.py``
的 Gauss / VacuumExcitation 与 ``data/scatterers.py`` 的气体损失峰表。
数值方案保持一致（Gauss 的 width 即 σ；Fermi×exp 衰减真空激发）。
"""
from __future__ import annotations

import numpy as np

# 各气体的 (能量损失, σ, 面积) 高斯峰表 —— 数值取自 inelasticscattering data/scatterers.py
_PEAKS = {
    "default": [(5.0, 0.15, 8.0)],
    "He": [
        (21.2, 0.05, 12.0),
        (23.03, 0.05, 5.0),
        (23.67, 0.05, 1.0),
        (24.01, 0.1, 0.1),
        (24.2, 0.1, 0.3),
        (27.0, 6.0, 0.24),
    ],
    "N2": [
        (9.1, 1.0, 1.0),
        (12.95, 0.35, 5.8),
        (14.15, 0.35, 3.8),
        (15.95, 0.5, 3.0),
        (17.6, 0.45, 1.5),
        (18.6, 0.45, 1.0),
    ],
    "O2": [
        (8.5, 0.4, 10.3),
        (10.0, 1.5, 3.0),
        (13.1, 0.4, 5.0),
        (14.1, 0.4, 3.0),
        (15.3, 0.4, 5.26),
        (15.3, 0.4, 3.5),
        (17.0, 0.8, 12.0),
        (18.8, 0.8, 5.7),
        (21.2, 0.8, 3.0),
    ],
}

# 真空激发 (exponent, edge, fermi_width, intensity) —— 同源
_VACUUM = {
    "default": (1.0, 2.0, 2.0, 50.0),
    "He": (0.006, 25.0, 10.0, 0.1),
    "N2": (0.1, 19.0, 2.0, 30.0),
    "O2": (0.1, 22.0, 2.0, 230.0),
}


def known_gases() -> list[str]:
    return sorted(_PEAKS)


def gauss(x: np.ndarray, position: float, sigma: float, area: float) -> np.ndarray:
    return (area / (sigma * np.sqrt(2 * np.pi))) * np.exp(
        -0.5 * ((x - position) / sigma) ** 2
    )


def vacuum_excitation(
    x: np.ndarray, exponent: float, edge: float, fermi_width: float, intensity: float
) -> np.ndarray:
    """Fermi 阶跃 × exp 衰减（与 inelasticscattering VacuumExcitation 一致）。"""
    fermi = 1.0 / (np.exp((edge - x) / (0.1 * fermi_width)) + 1.0)
    power = np.exp(-(x + edge) * exponent)
    return (fermi * power) * intensity


def build_loss(gas: str, step: float, e_max: float = 150.0) -> np.ndarray:
    """构建给定气体在 [0, e_max] 能量损失轴上的损失函数（未归一化）。"""
    if gas not in _PEAKS:
        raise ValueError(f"未知气体: {gas}（可选 {known_gases()}）")
    x = np.arange(0.0, e_max + step, step)
    loss = np.zeros_like(x)
    for position, sigma, area in _PEAKS[gas]:
        loss += gauss(x, position, sigma, area)
    loss += vacuum_excitation(x, *_VACUUM[gas])
    return loss
