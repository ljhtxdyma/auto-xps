"""lmfit 精修引擎测试。"""
from pathlib import Path

import numpy as np
import pytest

from scipy.integrate import cumulative_trapezoid

from autoxps.core.model import XPSRegion
from autoxps.fit.backgrounds import shirley_background
from autoxps.fit.refine import RefineResult, refine
from autoxps.knowledge.library import ReferenceLibrary
from autoxps.sim.augment import broaden, shift_x
from contracts import call, raises, require

REFS = Path(__file__).parents[1] / "data" / "references"
STEP = 0.1


@pytest.fixture(scope="module")
def library():
    return call(ReferenceLibrary.load, REFS)


def test_shirley_flat_plus_tail():
    """平底 + 主峰 + 右侧损失阶跃 → 背景两端贴底、右侧到平台。"""
    y = np.ones(701) * 0.2
    y[300:320] += 5.0
    y[330:701] += 1.5  # 高 BE 侧损失平台
    bg = call(shirley_background, y, STEP)
    assert bg[0] == pytest.approx(0.2, abs=0.05)  # 左端贴原始底
    assert bg[-1] == pytest.approx(1.7, abs=0.15)  # 右端到平台
    assert bg[250] < bg[500]  # 主峰后抬升


def shirley_reference(y, step, n_iter=12):
    """Shirley 背景的定义式逐步写出：底与高 BE 平台取自两端；
    每轮 S ← 台阶高度 × 归一化的 ∫(y − 底 − S)₊，积分用梯形。"""
    bottom = float(np.min(y[: max(5, len(y) // 50)]))
    rise = max(float(np.mean(y[-max(5, len(y) // 100):])) - bottom, 1e-12)
    s = np.zeros_like(y)
    for _ in range(n_iter):
        integrand = np.maximum(y - bottom - s, 0.0)
        cumulative = np.concatenate([[0.0], np.cumsum((integrand[1:] + integrand[:-1]) * step / 2.0)])
        if cumulative[-1] <= 1e-12:
            break
        s = rise * cumulative / cumulative[-1]
    return bottom + s


def test_shirley_matches_its_definition_step_by_step():
    """与定义式的参考实现逐点一致。两端各铺一段斜坡：端点窗口取几个点、底和平台怎么算，
    任何一处改动都会让结果不同（只查两端和单调性查不出来）。"""
    points = 900
    x = np.arange(points) * STEP
    y = 0.2 + 100.0 * np.exp(-((x - 30.) / 1.5) ** 2) + 1.0 * (x > 35.)
    y[:300] += np.linspace(2.0, 0.0, 300)
    y[-300:] += np.linspace(0.0, 2.0, 300)
    for n_iter in (1, 12):
        np.testing.assert_allclose(call(shirley_background, y, STEP, n_iter), shirley_reference(y, STEP, n_iter),
                                   atol=1e-10)
    flat = np.full(400, 0.3)
    np.testing.assert_allclose(call(shirley_background, flat, STEP), flat, atol=1e-12)  # 没有台阶：背景就是底


def test_converged_shirley_satisfies_its_own_equation():
    """迭代收敛后 S(E) = K·∫(y − 底 − S)₊，K 使右端到达高 BE 端平台。只查两端数值查不出被积函数里的符号改动。"""
    y = np.ones(701) * 0.2
    y[300:320] += 5.0
    y[330:701] += 1.5
    s = call(shirley_background, y, STEP, 60) - 0.2
    integrand = np.clip(y - 0.2 - s, 0.0, None)
    cumulative = np.concatenate([[0.0], cumulative_trapezoid(integrand, dx=STEP)])
    assert s[-1] == pytest.approx(1.5, abs=1e-12)
    assert np.abs(s - s[-1] * cumulative / cumulative[-1]).max() < 1e-9
    assert (np.diff(s) >= -1e-12).all()


def test_shirley_end_windows_take_five_points_when_the_spectrum_is_short():
    """不足 300 个点时，低 BE 端的底取最前 5 个点，高 BE 端的平台取最后 5 个点：第 6 个点和倒数第 6 个点不参与。"""
    y = np.full(60, 10.0)
    y[5] = 4.0
    y[-6] = 200.0
    y[-5:] = 20.0
    bg = call(shirley_background, y, STEP)
    assert bg[0] == pytest.approx(10.0, abs=1e-12)  # 左端是底
    assert bg[-1] == pytest.approx(20.0, abs=1e-9)  # 右端贴上 10 + (20 − 10)


def test_shirley_step_below_one_count_is_still_the_full_step():
    """台阶不足 1 个计数、面积不足 1 时照常迭代：底和平台的下限只在两者相等时起作用。"""
    y = np.full(100, 10.0)
    y[-5:] = 10.5  # 面积 0.5 × 5 × 0.1 = 0.25
    bg = call(shirley_background, y, STEP)
    assert bg[0] == pytest.approx(10.0, abs=1e-12)
    assert bg[-1] == pytest.approx(10.5, abs=1e-9)


def test_shirley_background_of_a_spectrum_without_a_step_is_the_floor():
    """高 BE 端平台不高于低 BE 端的底时没有损失台阶：背景就是底（最前 5 个点的最小值），不抬升。"""
    y = 10.0 - 0.02 * np.arange(100)
    np.testing.assert_allclose(call(shirley_background, y, STEP), 9.92, atol=1e-9)


def test_shirley_background_iterates_twelve_times_by_default(monkeypatch):
    from autoxps.fit import backgrounds

    integrals = []
    original = backgrounds.cumulative_trapezoid

    def counting(*args, **kwargs):
        integrals.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(backgrounds, "cumulative_trapezoid", counting)
    y = 10.0 + 100.0 * np.exp(-0.5 * ((np.arange(200) - 80.0) / 15.0) ** 2)
    call(shirley_background, y, STEP)
    assert len(integrals) == 12
    integrals.clear()
    call(shirley_background, y, STEP, 3)
    assert len(integrals) == 3


def test_refine_recovers_known_mixture(library):
    grid = library.grid
    matrix = library.matrix()
    matrix = matrix / matrix.max(axis=1, keepdims=True)
    truth = np.array([0.2, 0.5, 0.3])
    clean = matrix.T @ truth
    require(clean.shape == grid.shape, "混合谱应与参考网格同长")
    broadened = call(broaden, clean, STEP, 0.6)  # 已知展宽：长度不变
    require(broadened.shape == clean.shape, "展宽不改变谱长")
    clean = call(shift_x, broadened, 1.2, STEP)  # 已知漂移
    require(clean.shape == grid.shape, "漂移不改变谱长")
    y = clean + 0.05 + 0.03 * np.linspace(0, 1, 701)  # 底与线性
    region = call(XPSRegion, name="synthetic", be=grid, counts=y * 1000.0)
    result = call(refine, region, library)
    assert result is not None
    raw_truth = truth / library.matrix().max(axis=1)
    raw_truth /= raw_truth.sum()
    assert np.allclose(result.fractions, raw_truth, atol=0.05)
    assert abs(result.shift_eV - 1.2) < 0.4
    assert result.r_squared > 0.95


def test_refine_with_initial_guess(library):
    grid = library.grid
    matrix = library.matrix()
    matrix = matrix / matrix.max(axis=1, keepdims=True)
    truth = np.array([0.7, 0.1, 0.2])
    region = call(XPSRegion, name="s2", be=grid, counts=(matrix.T @ truth) * 500)
    result = call(refine, region, library, init_fractions=np.array([0.5, 0.2, 0.3]))
    assert result is not None
    raw_truth = truth / library.matrix().max(axis=1)
    raw_truth /= raw_truth.sum()
    assert np.allclose(result.fractions, raw_truth, atol=0.05)


def test_refine_rejects_flat_region(library):
    grid = library.grid
    flat = call(XPSRegion, name="flat", be=grid, counts=np.full(701, 100.0))
    raises(ValueError, refine, flat, library, match="平坦")


def test_refine_result_is_simple_dictable(library):
    """RefineResult 的关键字段可直接用于 GUI/报告。"""
    matrix = library.matrix()
    matrix = matrix / matrix.max(axis=1, keepdims=True)
    region = call(XPSRegion,
        name="s3", be=library.grid, counts=(matrix.T @ [0.3, 0.4, 0.3]) * 300
    )
    r = call(refine, region, library)
    assert isinstance(r, RefineResult)
    assert set(r.phases) == set(library.phase_names)
    assert abs(r.fractions.sum() - 1.0) < 1e-6


def test_refine_masks_uncovered_window(library):
    """实测窗口比参考窄时：只拟合重叠段，仍能恢复分数。"""
    grid = library.grid
    matrix = library.matrix()
    matrix = matrix / matrix.max(axis=1, keepdims=True)
    truth = np.array([0.3, 0.4, 0.3])
    full = matrix.T @ truth
    be_narrow = grid[:500]  # 只覆盖前 500 点
    region = call(XPSRegion, name="narrow", be=be_narrow, counts=full[:500] * 100)
    result = call(refine, region, library)
    assert result is not None
    raw_truth = truth / library.matrix().max(axis=1)
    raw_truth /= raw_truth.sum()
    assert np.allclose(result.fractions, raw_truth, atol=0.08)
    assert result.model_curve.shape == grid.shape


def test_refine_rejects_tiny_overlap(library):
    grid = library.grid
    region = call(XPSRegion,
        name="tiny", be=grid[:30], counts=np.abs(np.random.default_rng(1).normal(10, 1, 30))
    )
    raises(ValueError, refine, region, library, match="重叠")


def mixture(library, weights=(0.3, 0.4, 0.3)):
    """按权重混合峰归一参考谱，返回落在参考网格上的合成谱。"""
    matrix = library.matrix() / library.matrix().max(axis=1, keepdims=True)
    mixed = matrix.T @ np.asarray(weights)
    require(mixed.shape == library.grid.shape, "混合谱应与参考网格同长")  # 长度不对时，调用方在测试代码里的运算会抛 ValueError
    return mixed


@pytest.mark.parametrize("points,accepted", [(50, True), (49, False)])
def test_overlap_of_fifty_grid_points_is_the_minimum(library, points, accepted):
    grid = library.grid
    full = mixture(library)
    start = 200
    region = call(XPSRegion, name=f"overlap{points}", be=grid[start:start + points],
                       counts=full[start:start + points] * 100)
    if accepted:
        result = call(refine, region, library)
        assert result is not None, "恰好 50 个重叠网格点应允许精修"
        assert result.diagnostics.n_points == points  # 两端实测点所在网格点都计入窗口
    else:
        raises(ValueError, refine, region, library, match="重叠")


@pytest.mark.parametrize("limit", [1.0, 0.5])
def test_any_positive_finite_shift_limit_is_accepted(library, limit):
    grid = library.grid
    region = call(XPSRegion, name="limit", be=grid, counts=mixture(library) * 300)
    assert call(refine, region, library, max_shift=limit) is not None


@pytest.mark.parametrize("limit", [0, -1., np.nan, np.inf])
def test_shift_limit_must_be_a_finite_positive_number(library, limit):
    grid = library.grid
    region = call(XPSRegion, name="limit", be=grid, counts=mixture(library) * 300)
    raises(ValueError, refine, region, library, max_shift=limit, match="漂移")


def test_model_curve_is_the_phase_sum_plus_a_linear_background_consistent_with_r_squared(library):
    """全网格模型 = Σ 逐相曲线 + 线性本底，并与残差统计同源；合成谱带明显线性本底，
    本底斜率项的符号错误只有在这种谱上才查得出。"""
    grid = library.grid
    y = mixture(library, (0.2, 0.5, 0.3)) + 0.05 + 0.08 * np.linspace(0, 1, len(grid))
    region = call(XPSRegion, name="sloped", be=grid, counts=y * 1000.0)
    result = call(refine, region, library)
    assert result is not None, "带线性本底的合成谱应能精修"
    xn = np.linspace(0.0, 1.0, len(grid))
    background = call(np.subtract, result.model_curve, sum(curve for _, curve in result.phase_curves))
    slope, intercept = np.polyfit(xn, background, 1)
    assert abs(slope) > 0.01, "合成谱带线性本底，拟合本底的斜率不应为 0"
    np.testing.assert_allclose(background, intercept + slope * xn, atol=1e-9)
    observed = region.resample_onto(grid).counts / result.normalization_peak
    mask = (grid >= region.be[0]) & (grid <= region.be[-1])
    residual = (result.model_curve - observed)[mask]
    total = float(np.sum((observed[mask] - observed[mask].mean()) ** 2))
    assert result.r_squared == pytest.approx(1.0 - float(np.sum(residual ** 2)) / total, abs=1e-9)
    assert result.diagnostics.n_points == int(mask.sum())
    assert result.diagnostics.residual_rmse == pytest.approx(np.sqrt(np.mean(residual ** 2)), abs=1e-12)


def test_flatness_is_relative_to_the_peak_with_a_floor_of_one_count(library):
    """峰高 100 的谱起伏 0.5e-7（小于 1e-9×100）算平坦；峰高 1.5 的谱起伏 1.7e-9
    （介于 1e-9×1.5 与 1e-9×2 之间）不算平坦——下限只取 1.0。"""
    grid = library.grid
    scaled = np.full(len(grid), 100.0)
    scaled[300] += 0.5e-7
    raises(ValueError, refine, call(XPSRegion, name="relatively flat", be=grid, counts=scaled), library, match="平坦")
    small = np.full(len(grid), 1.5)
    small[300] += 1.7e-9
    call(refine, call(XPSRegion, name="not flat", be=grid, counts=small), library)  # 契约：不抛异常


def test_spectrum_flat_on_the_reference_grid_is_rejected(library):
    """原始点不平（网格外两端为 0），但落在参考网格上恒定：同样拒绝。"""
    grid = library.grid
    be = np.array([grid[0] - STEP, grid[0], grid[-1], grid[-1] + STEP])
    region = call(XPSRegion, name="flat on grid", be=be, counts=np.array([0.0, 5.0, 5.0, 0.0]))
    raises(ValueError, refine, region, library, match="平坦")


def test_constant_window_has_zero_total_sum_and_reports_zero_r_squared(library):
    """窗口内恒定（总平方和为 0）时 R² 记 0；网格外的点让原始谱不至于被判为平坦。"""
    grid = library.grid
    be = np.sort(np.append(grid[:601], grid[100] + STEP / 2))
    counts = np.full(len(be), 5.0)
    counts[np.searchsorted(be, grid[100] + STEP / 2)] = 9.0  # 不在网格上的尖点，插值后看不见
    region = call(XPSRegion, name="constant window", be=be, counts=counts)
    result = call(refine, region, library)
    assert result is not None and result.r_squared == 0.0


def test_optimizer_box_is_bounded_and_the_last_fraction_is_implicit():
    """优化参数的上下限是模型的一部分：漂移 ±max_shift、FWHM 0–2 eV、幅度 0.2–2、本底 0–0.4 与 ±0.1；
    最后一相的分数由其余相推出。"""
    from autoxps.fit.refine import _build_params

    params = call(_build_params, 3, None, 3.0)
    assert {name: (parameter.min, parameter.max) for name, parameter in params.items() if name != "f_last"} == {
        "shift_eV": (-3.0, 3.0), "sigma_eV": (0.0, 2.0), "amplitude": (0.2, 2.0),
        "bg0": (0.0, 0.4), "bg1": (-0.1, 0.1), "f0": (0.0, 1.0), "f1": (0.0, 1.0)}
    assert [params[name].value for name in ("shift_eV", "sigma_eV", "amplitude", "bg0", "bg1")] == [
        0.0, 0.3, 1.0, 0.05, 0.0]
    assert params["f0"].value == params["f1"].value == pytest.approx(1 / 3)
    assert params["f_last"].value == pytest.approx(1 / 3)
    params["f0"].set(value=0.6)
    params["f1"].set(value=0.3)
    assert params["f_last"].value == pytest.approx(0.1)
    single = call(_build_params, 1, None, 1.0)
    assert single["f_last"].value == 1.0 and "f0" not in single  # 单相时最后一相就是全部


def test_refine_reports_zero_r_squared_when_the_measured_window_has_no_variance(library):
    """实测窗口落在参考网格上没有起伏时 R² 无定义：按 0 报告，不把无定义的商报成 1。"""
    grid = library.grid
    inner = grid[:401]  # 实测只覆盖网格前 401 点，窗口外补零，整条重采样谱因而不是平坦的
    be = np.sort(np.concatenate([inner[:-1], (inner[:-1] + inner[1:]) / 2, inner[-1:]]))
    counts = np.where(np.isin(be, grid), 100., 300.)  # 网格点上恒为 100，相邻中点处为 300
    region = call(XPSRegion, name="aliased", be=be, counts=counts)
    resampled = call(getattr, call(call(getattr, region, "resample_onto"), grid), "counts")
    assert (resampled[:401] == 100.0).all() and (resampled[401:] == 0.0).all()  # 前提：窗口内没有起伏
    result = call(refine, region, library)
    require(result is not None, "混叠谱应完成精修")
    assert result.r_squared == 0.0
    assert np.isfinite(result.fractions).all() and abs(result.fractions.sum() - 1.0) < 1e-6


def test_r_squared_is_the_ratio_of_the_sums_even_when_the_window_variance_is_below_one(library):
    """峰高只占最大计数三成的弱峰谱（恒定本底占七成）：归一后窗口内的总平方和不足 1。R² 仍由两个平方和相除得到，
    不因总平方和不足 1 而记成 0——记 0 的条件只有总平方和为 0。这样的谱目前拟合得并不好（本底参数的上限是 0.4，
    表示不了这么高的恒定本底），R² 因而是负的；这里核对的是 R² 的算法，不是拟合的好坏。"""
    grid = library.grid
    y = 0.7 + 0.3 * mixture(library, (0.2, 0.5, 0.3))
    region = call(XPSRegion, name="weak peak", be=grid, counts=y * 20000.0)
    result = call(refine, region, library)
    require(result is not None, "弱峰合成谱应完成精修")
    observed = region.resample_onto(grid).counts / result.normalization_peak
    total = float(np.sum((observed - observed.mean()) ** 2))
    assert 0.0 < total < 1.0  # 前提：有起伏，但总平方和不足 1
    residual = result.model_curve - observed
    assert result.r_squared == pytest.approx(1.0 - float(np.sum(residual ** 2)) / total, abs=1e-9)
