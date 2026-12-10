"""测量效应增强：漂移 / 展宽 / 噪声 / 散射 / 背景。"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from autoxps.sim.backends.gas_scatter import scatter_iterative
from autoxps.sim.backends.loss_functions import build_loss


@dataclass
class AugmentConfig:
    """增强参数随机范围（默认对齐 xpsdeeplearning 仿真范围）。"""

    shift_eV: tuple[float, float] = (-5.0, 5.0)
    fwhm_eV: tuple[float, float] = (0.3, 3.0)
    snr: tuple[float, float] = (2.0, 35.0)
    scatter_prob: float = 0.3
    scatter_p: tuple[float, float] = (0.05, 0.35)
    scatter_events: tuple[int, int] = (2, 6)
    tougaard_prob: float = 0.5
    tougaard_b: tuple[float, float] = (3.0, 25.0)
    linear_prob: float = 0.3
    window_prob: float = 0.5
    window_keep: tuple[float, float] = (0.45, 1.0)
    gases: tuple[str, ...] = ("default", "He", "N2", "O2")

    def __post_init__(self) -> None:
        for name in ("shift_eV", "fwhm_eV", "snr", "scatter_p", "tougaard_b"):
            lo, hi = getattr(self, name)
            if not lo < hi:
                raise ValueError(f"{name} 需要 lo < hi")
        if not 0.0 <= self.scatter_prob <= 1.0:
            raise ValueError("scatter_prob 需在 [0,1]")


def shift_x(counts: np.ndarray, shift: float, step: float) -> np.ndarray:
    """沿索引平移谱（+shift eV → 高 BE 方向），空出边缘零填充。"""
    n = int(round(shift / step))
    if n == 0:
        return counts.copy()
    out = np.zeros_like(counts, dtype=float)
    if n > 0:
        out[n:] = counts[:-n]
    else:
        out[:n] = counts[-n:]
    return out


def broaden(counts: np.ndarray, step: float, fwhm: float) -> np.ndarray:
    """单位面积高斯核展宽，保留输入长度；窗口外的尾部不作回补。"""
    sigma_samples = (fwhm / 2.3548) / step
    if sigma_samples < 0.5:
        return counts.astype(float)
    radius = int(np.ceil(4 * sigma_samples))
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (x / sigma_samples) ** 2)
    kernel /= kernel.sum()
    convolved = np.convolve(counts, kernel, mode="full")
    return convolved[radius:radius + len(counts)]


def add_poisson_noise(
    counts: np.ndarray, snr: float, rng: np.random.Generator
) -> np.ndarray:
    """按目标峰信噪比施加泊松计数噪声（保持原强度尺度）。"""
    peak = counts.max()
    if peak <= 0:
        raise ValueError("全零谱无法加噪")
    lam = (counts / peak) * snr**2  # 峰期望计数 = SNR² → 峰 SNR 恰为目标
    return rng.poisson(lam) * (peak / snr**2)


def tougaard_background(counts: np.ndarray, step: float, b: float, c: float = 1643.0) -> np.ndarray:
    """U2 型 Tougaard 损失背景（B 参数随机量级，用于增强）。"""
    n = len(counts)
    loss_axis = np.arange(n) * step
    kernel = (b * loss_axis) / (c + loss_axis**2) ** 2
    kernel[0] = 0.0
    convolved = np.convolve(counts, kernel, mode="full")[:n]
    return convolved


def add_linear_background(
    counts: np.ndarray, slope: float, offset: float
) -> np.ndarray:
    return (counts + offset) + slope * np.arange(len(counts))


def window_mask(counts: np.ndarray, rng: np.random.Generator, keep_frac: float) -> np.ndarray:
    """随机保留一段连续窗口，窗口外置零（模拟实测区域与训练窗口的错位）。"""
    n = len(counts)
    width = max(int(n * keep_frac), 2)
    start = int(rng.integers(0, (n - width) + 1))
    out = np.zeros_like(counts, dtype=float)
    out[start : start + width] = counts[start : start + width]
    return out


def augment_random(
    counts: np.ndarray,
    step: float,
    rng: np.random.Generator,
    cfg: AugmentConfig | None = None,
) -> np.ndarray:
    """总入口：依次施加窗口遮罩→随机漂移→展宽→散射→背景→噪声，返回 max 归一谱。"""
    cfg = cfg or AugmentConfig()
    out = counts.astype(float)
    if rng.random() < cfg.window_prob:
        keep = rng.uniform(*cfg.window_keep)
        out = window_mask(out, rng, keep)
    out = shift_x(out, rng.uniform(*cfg.shift_eV), step)
    out = broaden(out, step, rng.uniform(*cfg.fwhm_eV))
    if rng.random() < cfg.scatter_prob:
        out = _random_scatter(out, step, rng, cfg)
    out = _random_background(out, step, rng, cfg)
    out = add_poisson_noise(out, rng.uniform(*cfg.snr), rng)
    peak = out.max()
    return out / peak if peak > 0 else out

def _random_scatter(
    out: np.ndarray, step: float, rng: np.random.Generator, cfg: AugmentConfig
) -> np.ndarray:
    loss = build_loss(rng.choice(cfg.gases), step=step, e_max=150.0)
    return scatter_iterative(
        out,
        loss,
        inelastic_prob=rng.uniform(*cfg.scatter_p),
        n_events=int(rng.integers(*cfg.scatter_events)),
        norm_factor=rng.uniform(0.6, 1.0),
    )


def _random_background(
    out: np.ndarray, step: float, rng: np.random.Generator, cfg: AugmentConfig
) -> np.ndarray:
    if rng.random() < cfg.tougaard_prob:
        out = out + tougaard_background(out, step, rng.uniform(*cfg.tougaard_b))
    if rng.random() < cfg.linear_prob:
        out = add_linear_background(out, rng.uniform(-0.005, 0.005), rng.uniform(0.0, 0.02))
    return np.clip(out, 0.0, None)
