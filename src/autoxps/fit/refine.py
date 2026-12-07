"""包络精修：CNN 相分数 → lmfit 物理参数。

内部模型：``y_norm ≈ A·Σᵢ wᵢ·shift(broaden(refᵢ / peakᵢ)) + bg₀ + bg₁·x̂``。
内部峰归一权重为 w；输入/输出 fractions 为原参考谱系数 f，
``wᵢ = fᵢ·peakᵢ / Σⱼ(fⱼ·peakⱼ)``，输出再逆变换，不改变曲线。
- 文献参考谱自带其非弹性损失尾（"as-measured"参考），故不做背景预扣，
  额外背景用小幅线性项吸收仪器/样品差异。
- 自由度：各相分数（和约束 1）、整体能量漂移、附加高斯展宽、幅度 A、线性本底。
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import lmfit
import numpy as np

from autoxps.core.fit_diagnostics import (
    BOUND_PARAMETERS,
    FitDiagnostics,
    measure_fit_diagnostics,
    parameter_bound_hits,
)
from autoxps.core.model import XPSRegion
from autoxps.core.results import PEAK_REFERENCE_BASIS, RAW_REFERENCE_BASIS
from autoxps.knowledge.library import ReferenceLibrary
from autoxps.sim.augment import broaden, shift_x


def _smooth_shift(counts: np.ndarray, shift: float, step: float) -> np.ndarray:
    """亚采样平滑移位：相邻整数移位线性插值（保证对 shift 的连续梯度）。"""
    pos = shift / step
    k = int(np.floor(pos))
    delta = pos - k
    low = shift_x(counts, k * step, step)
    high = shift_x(counts, (k + 1) * step, step)
    return (1.0 - delta) * low + delta * high


@dataclass
class RefineResult:
    phases: list[str]
    fractions: np.ndarray
    shift_eV: float
    sigma_eV: float  # 历史字段名；实际数值是附加高斯展宽 FWHM，保留会话兼容
    r_squared: float
    model_curve: np.ndarray  # 含背景的完整拟合（与 y_norm 同标度）
    grid: np.ndarray
    phase_curves: list[tuple[str, np.ndarray]] | None = None  # 逐相贡献（含背景前）
    normalization_peak: float | None = None  # 重采样谱峰高，恢复真实计数尺度
    fraction_basis: str = PEAK_REFERENCE_BASIS  # 无标记历史结果保留逐相峰归一权重
    diagnostics: FitDiagnostics | None = None

    @property
    def fwhm_eV(self) -> float:
        """附加高斯展宽 FWHM（eV）；sigma_eV 的只读兼容别名。"""
        return self.sigma_eV


def refine(
    region: XPSRegion,
    library: ReferenceLibrary,
    init_fractions: np.ndarray | None = None,
    max_shift: float = 3.0,
    *,
    cancel_requested: Callable[[], bool] | None = None,
) -> RefineResult | None:
    """精修并返回原参考谱混合系数（与 CNN 训练标签一致）。

    内部仍以峰归一模板优化；仅在输入/输出转换系数，不改变曲线定义。
    主优化耗尽预算后，从原初值进行一次有界后备；普通失败仍返回 None。
    取消仅在优化阶段边界检查，不中途打断正在运行的优化器。谱平坦抛 ValueError。
    """
    if _is_flat(region.counts):
        raise ValueError("区域谱平坦或全零，无法精修")
    grid = library.grid
    step = float(grid[1] - grid[0])
    y_norm, mask, peak = _normalized_observation(region, grid)
    y_fit = y_norm[mask]

    refs, reference_peaks = _normalized_references(library)
    n_phases = refs.shape[0]
    xn = np.linspace(0.0, 1.0, len(y_norm))
    initial = _initial_peak_fractions(init_fractions, reference_peaks, max_shift)
    params = _build_params(n_phases, initial, max_shift)

    def residual(p: lmfit.Parameters) -> np.ndarray:
        shift = p["shift_eV"].value
        sigma = p["sigma_eV"].value
        fractions = _extract_fractions(p, n_phases)
        model = np.zeros_like(y_norm)
        for i in range(n_phases):
            comp = broaden(refs[i], step, sigma)
            model += fractions[i] * _smooth_shift(comp, shift, step)
        model = p["amplitude"].value * model
        model += p["bg0"].value + p["bg1"].value * xn
        return (model - y_norm)[mask]

    out = _minimize_refinement(residual, params, cancel_requested)
    if out is None:
        return None
    fractions_final = _extract_fractions(out.params, n_phases)
    phase_curves = _phase_curves(
        out.params, refs, step, fractions_final, library.phase_names
    )
    model_full = _phase_stack(out.params, xn, phase_curves)
    ss_res = float(np.sum(out.residual**2))
    ss_tot = float(np.sum((y_fit - y_fit.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return RefineResult(
        phases=list(library.phase_names),
        fractions=_raw_reference_fractions(fractions_final, reference_peaks),
        phase_curves=phase_curves,
        shift_eV=float(out.params["shift_eV"].value),
        sigma_eV=float(out.params["sigma_eV"].value),
        r_squared=r2,
        model_curve=model_full,
        grid=grid,
        normalization_peak=float(peak),
        fraction_basis=RAW_REFERENCE_BASIS,
        diagnostics=measure_fit_diagnostics(
            (model_full - y_norm)[mask], bound_hits=_refinement_bound_hits(out.params)
        ),
    )


def _refinement_bound_hits(params: lmfit.Parameters):
    hits = []
    for name in BOUND_PARAMETERS:
        parameter = params[name]
        if parameter.expr is None:
            hits.extend(parameter_bound_hits(name, parameter.value, parameter.min, parameter.max))
    return tuple(hits)


def _cancelled(cancel_requested) -> bool:
    return cancel_requested is not None and bool(cancel_requested())


def _successful(out) -> bool:
    return bool(out.success) and not getattr(out, "aborted", False)


def _primary_budget(params: lmfit.Parameters) -> int:
    """与 lmfit leastsq 的默认评估预算相同，显式记录以辨认本次预算。"""
    varying = sum(parameter.vary and parameter.expr is None for parameter in params.values())
    return 2000 * (varying + 1)


def _primary_budget_exhausted(out, budget: int) -> bool:
    """仅适用于本模块无 iter_cb 的受控调用；未知返回布局不重试。

    lmfit 1.3.4 会覆盖中止 message，故不匹配英文错误字符串。其内部
    SciPy maxfev 是自持预算的两倍；普通 aborted 或缺失预算证据不足以重试。
    以后若引入 iter_cb，必须另外保存取消原因，不能只据这些字段判断。
    """
    options = getattr(out, "call_kws", None)
    return (getattr(out, "method", None) == "leastsq"
            and getattr(out, "aborted", False)
            and getattr(out, "nfev", None) == budget
            and isinstance(options, dict) and options.get("maxfev") == 2 * budget)


def _minimize_refinement(residual, params, cancel_requested):
    if _cancelled(cancel_requested):
        return None
    budget = _primary_budget(params)
    initial = params.copy()
    try:
        out = lmfit.minimize(residual, params, method="leastsq", max_nfev=budget)
        if _successful(out):
            return out
        if not _primary_budget_exhausted(out, budget) or _cancelled(cancel_requested):
            return None
        out = lmfit.minimize(residual, initial, method="least_squares", max_nfev=2000)
    except (lmfit.MinimizerException, ValueError):
        return None
    return out if _successful(out) else None


def _normalized_references(library):
    refs = library.matrix()
    peaks = refs.max(axis=1)
    if not np.isfinite(peaks).all() or np.any(peaks <= 0):
        raise ValueError("参考谱峰高必须为有限正数")
    return refs / peaks[:, None], peaks


def _initial_peak_fractions(fractions, peaks, max_shift):
    if fractions is None:
        fractions = np.full(len(peaks), 1.0 / len(peaks))
    _validate_initial_fractions(fractions, len(peaks), max_shift)
    return _convert_fraction_basis(np.asarray(fractions, dtype=float), peaks)


def _raw_reference_fractions(weights, peaks):
    return _convert_fraction_basis(weights, peaks, inverse=True)


def _convert_fraction_basis(weights, peaks, inverse=False):
    """普通尺度直接乘除以保留优化初值精度；危险中间值回退对数换基。"""
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        scaled = weights / peaks if inverse else weights * peaks
        total = scaled.sum()
        normalized = scaled / total
    if _usable_direct_weights(weights, scaled, total, normalized):
        return normalized
    log_scales = -np.log(peaks) if inverse else np.log(peaks)
    return _reweight_fractions(weights, log_scales)


def _usable_direct_weights(weights, scaled, total, normalized):
    positive = weights > 0
    tiny = np.finfo(float).tiny  # 非零 subnormal 也可能因舍入显著歪曲系数比例。
    return (np.isfinite(total) and total > 0 and np.isfinite(scaled).all()
            and np.all(scaled[positive] >= tiny) and np.isfinite(normalized).all()
            and np.all(normalized[positive] >= tiny))


def _reweight_fractions(weights, log_scales):
    """在对数尺度换基，避免极大/极小参考峰高导致中间乘除溢出。"""
    positive = weights > 0
    logs = np.full(len(weights), -np.inf)
    logs[positive] = np.log(weights[positive]) + log_scales[positive]
    coefficients = np.exp(logs - logs.max())
    return coefficients / coefficients.sum()


def _normalized_observation(region, grid):
    """统一重采样尺度，并只允许有足够实测重叠的拟合窗口。"""
    y = region.resample_onto(grid).counts
    peak = y.max()
    if peak <= 0 or _is_flat(y):
        raise ValueError("区域谱平坦或全零，无法精修")
    mask = (grid >= region.be[0]) & (grid <= region.be[-1])
    if int(mask.sum()) < 50:
        raise ValueError("区域与参考窗口重叠不足 50 点，无法精修")
    return y / peak, mask, peak


def _phase_curves(
    params: lmfit.Parameters,
    refs: np.ndarray,
    step: float,
    fractions: np.ndarray,
    phase_names: list[str],
) -> list[tuple[str, np.ndarray]]:
    """逐相贡献曲线（含幅度缩放，不含公共背景）。"""
    shift = params["shift_eV"].value
    sigma = params["sigma_eV"].value
    amp = params["amplitude"].value
    return [
        (phase_names[i], (amp * fractions[i]) * _smooth_shift(broaden(refs[i], step, sigma), shift, step))
        for i in range(len(phase_names))
    ]


def _phase_stack(
    params: lmfit.Parameters,
    xn: np.ndarray,
    phase_curves: list[tuple[str, np.ndarray]],
) -> np.ndarray:
    """全网格模型 = Σ 相贡献 + 线性本底。"""
    model = np.zeros_like(xn)
    for _, curve in phase_curves:
        model += curve
    return (model + params["bg0"].value) + params["bg1"].value * xn


def _is_flat(y: np.ndarray) -> bool:
    return float(y.max() - y.min()) < 1e-9 * max(float(y.max()), 1.0)


def _build_params(
    n_phases: int, init_fractions: np.ndarray | None, max_shift: float
) -> lmfit.Parameters:
    if init_fractions is None:
        init_fractions = np.full(n_phases, 1.0 / n_phases)
    _validate_initial_fractions(init_fractions, n_phases, max_shift)
    init_fractions = np.clip(np.asarray(init_fractions, dtype=float), 0.01, 0.99)
    init_fractions = init_fractions / init_fractions.sum()
    params = lmfit.Parameters()
    params.add("shift_eV", value=0.0, min=-max_shift, max=max_shift)
    params.add("sigma_eV", value=0.3, min=0.0, max=2.0)
    params.add("amplitude", value=1.0, min=0.2, max=2.0)
    params.add("bg0", value=0.05, min=0.0, max=0.4)
    params.add("bg1", value=0.0, min=-0.1, max=0.1)
    for i in range(n_phases - 1):
        params.add(f"f{i}", value=float(init_fractions[i]), min=0.0, max=1.0)
    names = [f"f{i}" for i in range(n_phases - 1)]
    params.add("f_last", expr=("1 - (" + " + ".join(names)) + ")" if names else "1")
    return params


def _validate_initial_fractions(fractions, count, max_shift):
    fractions = np.asarray(fractions, dtype=float)
    if fractions.shape != (count,) or not np.isfinite(fractions).all():
        raise ValueError("初始相分数维度不符或包含非有限值")
    if np.any(fractions < 0) or np.any(fractions > 1) or fractions.sum() <= 0:
        raise ValueError("初始相分数超出范围或全部为零")
    if not np.isfinite(max_shift) or max_shift <= 0:
        raise ValueError("最大能量漂移必须为有限正数")


def _extract_fractions(params: lmfit.Parameters, n_phases: int) -> np.ndarray:
    values = [params[f"f{i}"].value for i in range(n_phases - 1)]
    values.append(params["f_last"].value)
    arr = np.clip(np.array(values), 0.0, 1.0)
    return arr / arr.sum()
