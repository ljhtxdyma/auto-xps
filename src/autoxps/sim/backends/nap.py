"""NAP-XPS（近常压 XPS）气体散射评估。

物理与气体参数摘自 surfaceanalytics/inelasticscattering（MIT，
https://github.com/surfaceanalytics/inelasticscattering/tree/da549dde788a55084c565bbc5f89ebf9cbae4263）
的 data/scatterers.json（2026-12-05 逐值核对）——该项目即为近常压 XPS 的气体散射
模拟而写：电子从样品到分析器穿过气体环境，与气体分子非弹性碰撞损失动能，
在谱上产生散射尾巴与强度衰减。

- 非弹性截面 σ（nm²，文件里的 inelastic_xsect）：He 0.0045 / H₂ 0.012 /
  N₂ 0.0315 / O₂ 0.0295。平均自由程和散射占比只用这组截面，与上游一致。
- LOSS_BANDS 只收录该文件里的部分高斯带：He、H₂ 的高斯带全部收录（He 21.09 eV 带的
  强度这里取 1.0——inelasticscattering 的文件里是 0，xpsdeeplearning 的同名副本里是 1；
  He 另有一条强度最大的 Lorentz 线、H₂ 另有真空激发分量，均未收录），N₂ 省略
  14.9~22.0 eV 的 5 条，O₂ 省略 7.0~30.4 eV 的 11 条高斯带，各气体的 Tougaard 分量也
  未收录。loss_curve 因此只是归一化的形状示意，用于前向散射预览，不是上游完整的
  损失函数。界面分析不读取本模块；训练增强用的是 loss_functions.py 的完整峰表。
- loss_curve 把每条带的强度直接当作峰高叠加后再归一化；上游和 loss_functions.py 的高斯是
  面积归一化的（峰高 = 强度/(σ·√2π)），所以各带的相对峰高与上游不同。

换算（Beer-Lambert，与上游 Algorithm0 一致）：
- 数密度 n = P/(k_B·T)
- 非弹性平均自由程 λ = 1/(σ·n)
- 单程非弹性散射概率 p = 1 − exp(−σ·n·d)（d = 样品-分析器距离）
"""
from __future__ import annotations

import math

import numpy as np

_K_B = 1.380649e-23  # J/K
_PA_PER_MBAR = 100.0
_NM3_PER_M3 = 1e-27  # 1 m³ = 1e27 nm³ → 数密度 n[nm⁻³] = n[m⁻³] × 1e-27

GAS_XSECT_NM2: dict[str, float] = {
    "He": 0.0045,
    "H2": 0.012,
    "N2": 0.0315,
    "O2": 0.0295,
}

# 损失函数高斯分解：(位置 eV, 宽 eV, 相对强度)——用于前向散射预览
LOSS_BANDS: dict[str, list[tuple[float, float, float]]] = {
    "He": [(23.05, 0.2, 50.0), (24.8, 0.5, 30.0), (24.1, 0.3, 35.0),
           (26.3, 0.7, 25.0), (21.09, 0.09, 1.0)],
    "H2": [(12.5, 0.45, 5.4), (14.6, 2.0, 6.0), (13.5, 0.4, 1.0),
           (19.5, 3.5, 3.0), (26.0, 5.0, 0.9), (18.0, 2.0, 0.5)],
    "N2": [(9.1, 1.0, 0.7), (12.83, 0.2, 8.01), (14.0, 0.2, 4.5),
           (15.9, 0.2, 1.9), (16.3, 0.15, 0.8), (13.4, 0.2, 1.5), (15.2, 0.2, 1.1)],
    "O2": [(8.35, 0.55, 95.0), (16.2, 0.3, 8.0), (12.9, 0.4, 25.0),
           (14.1, 0.55, 25.0), (14.65, 0.4, 10.0)],
}


def _require_gas(gas: str) -> str:
    if gas not in GAS_XSECT_NM2:
        raise ValueError(f"未收录气体 {gas}（支持 {sorted(GAS_XSECT_NM2)}）")
    return gas


def gas_number_density_nm3(pressure_mbar: float, temperature_k: float = 300.15) -> float:
    """理想气体数密度（nm⁻³）：n = P/(k_B·T)。"""
    _positive_finite(pressure_mbar, "压强")
    _positive_finite(temperature_k, "温度")
    factor = (_PA_PER_MBAR * _NM3_PER_M3) / _K_B
    density = (pressure_mbar / temperature_k) * factor
    _positive_finite(density, "数密度计算结果")
    return density


def _positive_finite(value, name):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name}必须为有限正数")


def imfp_nm(gas: str, pressure_mbar: float, temperature_k: float = 300.15) -> float:
    """非弹性平均自由程 λ = 1/(σ·n)（nm）。"""
    _require_gas(gas)
    value = (1.0 / gas_number_density_nm3(pressure_mbar, temperature_k)) / GAS_XSECT_NM2[gas]
    _positive_finite(value, "平均自由程计算结果")
    return value


def inelastic_scattering_fraction(
    gas: str, pressure_mbar: float, distance_mm: float, temperature_k: float = 300.15
) -> float:
    """单程非弹性散射概率 p = 1 − exp(−σ·n·d)。"""
    _require_gas(gas)
    _positive_finite(distance_mm, "距离")
    n = gas_number_density_nm3(pressure_mbar, temperature_k)
    optical_depth = ((GAS_XSECT_NM2[gas] * n) * distance_mm) * 1e6
    return -math.expm1(-optical_depth)


def loss_curve(gas: str, step: float = 0.05, e_max: float = 40.0) -> np.ndarray:
    """归一化损失函数（能量损失轴 0~e_max eV），供前向散射卷积。"""
    _require_gas(gas)
    _positive_finite(step, "损失轴步长")
    _positive_finite(e_max, "损失轴上限")
    e = np.arange(0.0, e_max, step)
    loss = np.zeros_like(e)
    for pos, width, inten in LOSS_BANDS[gas]:
        loss += inten * np.exp(-0.5 * ((e - pos) / width) ** 2)
    total = loss.sum()
    if total <= 0:
        raise ValueError(f"{gas} 损失函数全零")
    return loss / total
