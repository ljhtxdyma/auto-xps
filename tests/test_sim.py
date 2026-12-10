"""仿真引擎测试：分数采样 / 线性组合 / 增强 / 散射。"""
import numpy as np
import pytest

from autoxps.sim.augment import (
    add_linear_background,
    add_poisson_noise,
    broaden,
    shift_x,
    tougaard_background,
    window_mask,
)
from autoxps.sim.backends.gas_scatter import scatter_iterative
from autoxps.sim.backends.loss_functions import build_loss, gauss, known_gases, vacuum_excitation
from autoxps.sim.combine import combine, sample_fractions
from contracts import call, raises

STEP = 0.1


def test_sample_fractions_simplex():
    rng = np.random.default_rng(0)
    for _ in range(50):
        f = call(sample_fractions, rng, 3)
        assert len(f) == 3
        assert f.sum() == pytest.approx(1.0, abs=1e-9)
        assert np.allclose(f * 10, np.round(f * 10))  # 0.1 网格
        assert (f >= 0).all()


def test_sample_fractions_reproducible():
    a = call(sample_fractions, np.random.default_rng(42), 4)
    b = call(sample_fractions, np.random.default_rng(42), 4)
    assert np.array_equal(a, b)


def test_sample_fractions_weight_distribution():
    """权重分布形状检验：上界变宽会产生更多极端分数（杀死 uniform 上界变异）。"""
    rng = np.random.default_rng(5)
    extreme = sum(1 for _ in range(4000) if call(sample_fractions, rng, 2).max() >= 0.9)
    # 经验值：上界 1.0 → ~9.2%；上界 2.0 → ~14.4%（相隔 >10σ）
    assert extreme / 4000 < 0.115


def test_sample_fractions_single_phase():
    """单相必须返回 [1.0]（杀死 n_phases<1 → <2 变异）。"""
    f = call(sample_fractions, np.random.default_rng(3), 1)
    assert f.shape == (1,)
    assert f[0] == 1.0


def test_sample_fractions_rejects_zero_phases():
    raises(ValueError, sample_fractions, np.random.default_rng(0), 0, match="相数")


def test_combine_mismatch_message_counts_rows():
    matrix = np.ones((3, 100))
    raises(ValueError, combine, matrix, np.array([0.5, 0.5]), match="矩阵相数 3")


def test_combine_matrix_times_fractions():
    rng = np.random.default_rng(1)
    matrix = rng.uniform(0, 1, size=(3, 100))
    f = np.array([0.2, 0.3, 0.5])
    combined = call(combine, matrix, f)
    assert combined.shape == (100,)
    assert np.allclose(combined, matrix.T @ f)


def test_shift_x_zero_is_identity():
    counts = np.abs(np.random.default_rng(2).normal(10, 2, 200))
    assert np.array_equal(call(shift_x, counts, 0.0, STEP), counts)


def test_shift_x_moves_peak_and_fills_edge():
    counts = np.zeros(201)
    counts[100] = 100.0
    shifted = call(shift_x, counts, 2.0, STEP)  # +2 eV → +20 点
    assert shifted[120] == pytest.approx(100.0)
    assert shifted[0] == 0.0  # 移入方向边缘零填充
    assert counts.sum() == pytest.approx(shifted.sum())


def test_broaden_delta_peak_fwhm():
    counts = np.zeros(1001)
    counts[500] = 1.0 / STEP  # 面积 1 的 delta
    fwhm = 2.0
    out = call(broaden, counts, STEP, fwhm)
    assert out.shape == counts.shape
    assert np.trapezoid(out, dx=STEP) == pytest.approx(1.0, rel=0.05)  # 面积守恒
    half = out.max() / 2
    above = out >= half
    width = above.sum() * STEP
    assert width == pytest.approx(fwhm, rel=0.3)


def test_broaden_delta_response_is_the_truncated_unit_area_gaussian_kernel():
    """δ 谱的响应就是核本身：σ = FWHM/2.3548/step 的离散高斯，截到 ±⌈4σ⌉ 个采样后归一化到单位面积，
    输出与输入同长。"""
    counts = np.zeros(41)
    counts[20] = 1.0
    fwhm = 0.8  # σ = 3.40 个采样，半径 14：核完整落在谱内
    sigma = fwhm / 2.3548 / STEP
    radius = int(np.ceil(4 * sigma))
    assert radius == 14
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    out = call(broaden, counts, STEP, fwhm)
    assert out.shape == counts.shape
    np.testing.assert_allclose(out[20 - radius:20 + radius + 1], kernel, rtol=1e-12, atol=0.0)
    assert out[:20 - radius].tolist() == [0.0] * (20 - radius)
    assert out[21 + radius:].tolist() == [0.0] * (20 - radius)


def test_broaden_threshold_is_half_a_sample():
    """σ 不足 0.5 个采样时不展宽（返回浮点副本）；刚超过 0.5 就按核展宽。"""
    counts = np.zeros(21)
    counts[10] = 5.0
    untouched = call(broaden, counts, STEP, 0.1)  # σ = 0.42 个采样
    assert untouched.dtype == float
    np.testing.assert_array_equal(untouched, counts)
    spread = call(broaden, counts, STEP, 0.13)  # σ = 0.55 个采样：开始展宽
    assert spread.shape == counts.shape
    assert spread[9] > 0.0 and spread[11] > 0.0
    assert spread.max() < 5.0


def test_poisson_noise_hits_target_snr():
    rng = np.random.default_rng(3)
    counts = 1000 * np.exp(-((np.arange(701) * STEP - 30) ** 2) / 8) + 10
    snr = 10.0
    noisy = call(add_poisson_noise, counts, snr, rng)
    residual = noisy - counts
    peak_zone = counts > counts.max() * 0.5  # 只在峰区度量（方差随计数变化）
    measured = counts.max() / residual[peak_zone].std()
    assert 0.6 * snr < measured < 1.6 * snr


def test_poisson_noise_keeps_the_mean_at_every_point_and_the_peak_scale():
    """噪声谱逐点期望等于原谱（峰的期望计数 = SNR²），幅度尺度不变；峰高不足 1 的谱同样可以加噪。
    取 400 次平均：各点均值的统计误差远小于容差。"""
    x = np.arange(401) * STEP
    counts = 100 * np.exp(-((x - 20.0) ** 2) / 2.0) + 5.0  # 峰 105 ≠ SNR²
    snr = 20.0
    rng = np.random.default_rng(11)
    draws = np.stack([call(add_poisson_noise, counts, snr, rng) for _ in range(400)])
    assert draws.shape == (400, 401)
    np.testing.assert_allclose(draws.mean(axis=0), counts, rtol=0.02, atol=0.6)
    small = counts / 250.0  # 峰 0.42
    small_draws = np.stack([call(add_poisson_noise, small, snr, rng) for _ in range(400)])
    np.testing.assert_allclose(small_draws.mean(axis=0), small, rtol=0.02, atol=0.006)
    raises(ValueError, add_poisson_noise, np.zeros(10), snr, np.random.default_rng(0), match="全零谱")


def test_tougaard_adds_nonnegative_tail():
    counts = np.zeros(501)
    counts[100:130] = 50.0
    bg = call(tougaard_background, counts, STEP, b=10.0)
    assert (bg >= -1e-9).all()
    # 损失背景应主要出现在主峰高 BE 侧（数组右侧）
    assert bg[400] > bg[50]


@pytest.mark.parametrize("c", [1643.0, 300.0])
def test_tougaard_impulse_response_is_the_u2_loss_kernel(c):
    """U2 型损失核 B·E/(C+E²)²，零损失处为 0；δ 谱的响应就是核本身（只凭"非负、有尾巴"杀不掉核内运算符的变异）。"""
    counts = np.zeros(201)
    counts[0] = 1.0
    loss_eV = np.arange(201) * STEP
    kernel = 10.0 * loss_eV / (c + loss_eV**2) ** 2
    kernel[0] = 0.0
    np.testing.assert_allclose(call(tougaard_background, counts, STEP, 10.0, c), kernel, rtol=1e-12, atol=0.0)


def test_tougaard_default_c_is_1643():
    """不传 C 时取 1643.0。"""
    counts = np.zeros(101)
    counts[0] = 1.0
    loss_eV = np.arange(101) * STEP
    kernel = 10.0 * loss_eV / (1643.0 + loss_eV**2) ** 2
    kernel[0] = 0.0
    np.testing.assert_allclose(call(tougaard_background, counts, STEP, 10.0), kernel, rtol=1e-12, atol=0.0)


def test_gauss_is_normalised_to_area_and_centred():
    """高斯峰：峰高 = area/(σ√2π)，峰位处取最大值，σ 处降到一半的 e^{-1/2}，积分为 area。"""
    x = np.linspace(480., 500., 4001)  # 步长 0.005
    profile = call(gauss, x, 490., 1.25, 60.)
    top = 60. / (1.25 * np.sqrt(2. * np.pi))
    assert profile.max() == pytest.approx(top, rel=1e-9)
    assert x[profile.argmax()] == pytest.approx(490., abs=1e-6)
    assert profile[2250] == pytest.approx(top * np.exp(-0.5), rel=1e-9)  # 491.25 eV = 峰位 + σ
    assert np.trapezoid(profile, dx=0.005) == pytest.approx(60., rel=1e-6)
    np.testing.assert_allclose(profile, profile[::-1], rtol=1e-9)


def test_vacuum_excitation_is_fermi_step_times_exponential_decay():
    x = np.array([-20., -1., 0., 5., 9.9, 10., 12., 40.])
    out = call(vacuum_excitation, x, 0.1, 10., 2., 30.)
    expected = 30. / (np.exp((10. - x) / 0.2) + 1.) * np.exp(-(x + 10.) * 0.1)
    np.testing.assert_allclose(out, expected, rtol=1e-12)
    assert out[2] == pytest.approx(0., abs=1e-10)  # 远低于阈值：没有真空激发
    assert out[-1] == pytest.approx(30. * np.exp(-5.), rel=1e-12)  # 远高于阈值：只剩指数衰减


def test_default_loss_is_the_listed_peak_plus_vacuum_excitation():
    x = np.arange(0.0, 150.0 + STEP, STEP)
    loss = call(build_loss, "default", step=STEP, e_max=150.0)
    expected = call(gauss, x, 5.0, 0.15, 8.0) + call(vacuum_excitation, x, 1.0, 2.0, 2.0, 50.0)
    np.testing.assert_allclose(loss, expected, rtol=1e-12)
    assert len(loss) == len(x)
    np.testing.assert_array_equal(call(build_loss, "default", step=STEP), loss)  # 不传 e_max 时取 150.0
    raises(ValueError, build_loss, "unknown gas", step=STEP)


def test_single_scattering_event_follows_the_recurrence():
    """一轮：new = p·norm·(谱向高 BE 移一位) + (1−p)·谱；损失函数取 δ（只在 1 个损失步长处有值）。
    多轮即对上一轮结果重复同一递推。"""
    counts = np.arange(1., 13.)
    delta_loss = np.zeros(12)
    delta_loss[1] = 5.0  # 只看形状：内部会归一化

    def once(current, prob, norm):
        return np.concatenate([[0.], prob * norm * current[:-1]]) + (1. - prob) * current

    once_default = once(counts, 0.3, 1.0)
    once_scaled = once(counts, 0.3, 0.9)
    np.testing.assert_allclose(call(scatter_iterative, counts, delta_loss, 0.3, 1), once_default, atol=1e-12)
    np.testing.assert_allclose(call(scatter_iterative, counts, delta_loss, 0.3, 1, 0.9), once_scaled, atol=1e-12)
    np.testing.assert_allclose(call(scatter_iterative, counts, delta_loss, 0.3, 2, 0.9),
                               once(once_scaled, 0.3, 0.9), atol=1e-12)
    raises(ValueError, scatter_iterative, counts, delta_loss, 1.5, 1)
    raises(ValueError, scatter_iterative, counts, delta_loss, 0.3, 0)


def test_linear_background_keeps_nonnegativity():
    rng = np.random.default_rng(4)
    counts = rng.uniform(5, 10, 100)
    out = call(add_linear_background, counts, slope=0.01, offset=1.0)
    assert (out >= 0).all()
    assert np.allclose(out, counts + 1.0 + 0.01 * np.arange(100))


def test_known_gases_build_losses():
    for gas in call(known_gases):
        loss = call(build_loss, gas, step=STEP, e_max=150.0)
        assert (loss >= -1e-9).all()
        assert loss.sum() > 0


# inelasticscattering 的 data/scatterers.py（da549dde）：(能量损失 eV, σ eV, 面积) 与
# (指数, 阈值 eV, Fermi 宽 eV, 强度)。loss_functions.py 的文档声明数值取自该文件，逐值列出以便对照。
UPSTREAM_PEAKS = {
    "default": [(5.0, 0.15, 8.0)],
    "He": [(21.2, 0.05, 12.0), (23.03, 0.05, 5.0), (23.67, 0.05, 1.0), (24.01, 0.1, 0.1),
            (24.2, 0.1, 0.3), (27.0, 6.0, 0.24)],
    "N2": [(9.1, 1.0, 1.0), (12.95, 0.35, 5.8), (14.15, 0.35, 3.8), (15.95, 0.5, 3.0),
           (17.6, 0.45, 1.5), (18.6, 0.45, 1.0)],
    "O2": [(8.5, 0.4, 10.3), (10.0, 1.5, 3.0), (13.1, 0.4, 5.0), (14.1, 0.4, 3.0), (15.3, 0.4, 5.26),
           (15.3, 0.4, 3.5), (17.0, 0.8, 12.0), (18.8, 0.8, 5.7), (21.2, 0.8, 3.0)],
}
UPSTREAM_VACUUM = {
    "default": (1.0, 2.0, 2.0, 50.0),
    "He": (0.006, 25.0, 10.0, 0.1),
    "N2": (0.1, 19.0, 2.0, 30.0),
    "O2": (0.1, 22.0, 2.0, 230.0),
}


def test_gas_loss_tables_match_the_cited_upstream_values():
    """气体损失峰表与真空激发参数逐值等于所引上游文件。训练增强的物理背景取决于这些数，
    抄错一位不会有任何别的测试报出来。"""
    from autoxps.sim.backends import loss_functions

    peaks = call(getattr, loss_functions, "_PEAKS")
    vacuum = call(getattr, loss_functions, "_VACUUM")
    assert {gas: sorted(rows) for gas, rows in peaks.items()} == {gas: sorted(rows) for gas, rows in UPSTREAM_PEAKS.items()}
    assert dict(vacuum) == UPSTREAM_VACUUM


def test_loss_components_follow_the_upstream_formulas():
    """Gauss 的峰高是 intensity/(σ√(2π))（12/(0.05×2.5066)≈95.747）、面积是 intensity；
    真空激发是 Fermi 阶跃 × 幂衰减 × 强度，定义同 inelasticscattering 的 model/base_model.py。"""
    assert call(gauss, np.array([21.2]), 21.2, 0.05, 12.0)[0] == pytest.approx(95.747, rel=1e-5)
    x = np.linspace(15.0, 30.0, 150001)
    assert np.trapezoid(call(gauss, x, 21.2, 0.05, 12.0), x) == pytest.approx(12.0, rel=1e-6)
    fermi = 1.0 / (np.exp((25.0 - x) / (0.1 * 10.0)) + 1.0)
    expected = fermi * np.exp(-(x + 25.0) * 0.006) * 0.1
    np.testing.assert_allclose(call(vacuum_excitation, x, 0.006, 25.0, 10.0, 0.1), expected, rtol=1e-12, atol=0.0)


def test_build_loss_sums_every_peak_and_the_vacuum_excitation_on_a_grid_from_zero():
    """损失函数 = 该气体全部高斯峰 + 真空激发，能量损失轴从 0 eV 到 e_max（含端点）。
    轴的起点错一个步长，散射尾就会整体错位。"""
    step, e_max = 0.25, 60.0
    x = np.arange(0.0, e_max + step, step)
    expected = np.zeros_like(x)
    for position, sigma, area in UPSTREAM_PEAKS["He"]:
        expected += area / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - position) / sigma) ** 2)
    exponent, edge, fermi_width, intensity = UPSTREAM_VACUUM["He"]
    expected += 1.0 / (np.exp((edge - x) / (0.1 * fermi_width)) + 1.0) * np.exp(-(x + edge) * exponent) * intensity
    np.testing.assert_allclose(call(build_loss, "He", step, e_max), expected, rtol=1e-12, atol=1e-12)


def test_scatter_moves_intensity_to_loss_side_and_scales():
    rng = np.random.default_rng(5)
    counts = np.zeros(701)
    counts[300:320] = 100.0
    loss = call(build_loss, "default", step=STEP, e_max=150.0)
    out = call(scatter_iterative,
        counts, loss, inelastic_prob=0.3, n_events=4, norm_factor=0.9
    )
    assert out.shape == counts.shape
    assert out.sum() < counts.sum()  # 角度损失使总量衰减
    assert out[400:701].sum() > 0  # 损失尾出现在高 BE 侧


def test_window_mask_contiguous_and_seeded():
    rng = np.random.default_rng(0)
    counts = np.arange(100, dtype=float)
    out = call(window_mask, counts, rng, keep_frac=0.5)
    nonzero = np.nonzero(out)[0]
    assert len(nonzero) == 50
    assert nonzero[-1] - nonzero[0] == 49  # 连续窗口
    assert (out[nonzero] == counts[nonzero]).all()


def test_window_mask_start_is_drawn_over_every_contiguous_position():
    """窗口起点在 [0, n − width] 上抽样：n = 10、保留一半时，6 个位置都要能出现，窗口恰为 5 个点。"""
    counts = np.ones(10)
    starts = set()
    for seed in range(300):
        out = call(window_mask, counts, np.random.default_rng(seed), 0.5)
        assert out.sum() == 5.0
        starts.add(int(np.flatnonzero(out)[0]))
    assert starts == set(range(6))


def test_window_mask_keeps_at_least_two_points():
    """按比例算出的窗口不足 2 个点时保留 2 个点。"""
    counts = np.arange(1.0, 5.0)
    out = call(window_mask, counts, np.random.default_rng(0), 0.25)  # int(4 × 0.25) = 1
    kept = np.flatnonzero(out)
    assert len(kept) == 2
    assert kept[1] == kept[0] + 1
    assert (out[kept] == counts[kept]).all()


def test_default_augmentation_applies_each_optional_step_with_its_configured_probability(monkeypatch):
    """不传配置时四个可选步骤各自按默认概率采用：窗口遮罩 0.5、散射 0.3、Tougaard 背景 0.5、线性背景 0.3。
    固定种子连续调用 400 次，数每一步被采用的次数；容差 ±0.1 约为 4 个标准差。"""
    from autoxps.sim import augment

    names = ("window_mask", "_random_scatter", "tougaard_background", "add_linear_background")
    calls = dict.fromkeys(names, 0)
    originals = {name: getattr(augment, name) for name in names}

    def counting(name):
        def wrapper(*args, **kwargs):
            calls[name] += 1
            return originals[name](*args, **kwargs)
        return wrapper

    for name in names:
        monkeypatch.setattr(augment, name, counting(name))
    counts = np.full(701, 10.0)
    rng = np.random.default_rng(20261204)
    for _ in range(400):
        call(augment.augment_random, counts, STEP, rng)
    assert 160 <= calls["window_mask"] <= 240
    assert 80 <= calls["_random_scatter"] <= 160
    assert 160 <= calls["tougaard_background"] <= 240
    assert 80 <= calls["add_linear_background"] <= 160


def test_augmentation_optional_steps_are_off_at_probability_zero_and_always_on_at_one(monkeypatch):
    """四个可选步骤的概率是"小于"比较：概率取 0 时一次也不采用，取 1 时每次都采用。概率 0.5 时比较方向
    反过来结果相同，所以要用 0 和 1 来分辨。"""
    from autoxps.sim import augment

    names = ("window_mask", "_random_scatter", "tougaard_background", "add_linear_background")
    calls = dict.fromkeys(names, 0)
    originals = {name: getattr(augment, name) for name in names}

    def counting(name):
        def wrapper(*args, **kwargs):
            calls[name] += 1
            return originals[name](*args, **kwargs)
        return wrapper

    for name in names:
        monkeypatch.setattr(augment, name, counting(name))
    counts = np.full(701, 10.0)
    rng = np.random.default_rng(7)
    off = augment.AugmentConfig(window_prob=0.0, scatter_prob=0.0, tougaard_prob=0.0, linear_prob=0.0)
    on = augment.AugmentConfig(window_prob=1.0, scatter_prob=1.0, tougaard_prob=1.0, linear_prob=1.0)
    for _ in range(40):
        call(augment.augment_random, counts, STEP, rng, off)
    assert calls == dict.fromkeys(names, 0)
    for _ in range(40):
        call(augment.augment_random, counts, STEP, rng, on)
    assert calls == dict.fromkeys(names, 40)


def test_default_augmentation_draws_every_random_parameter_inside_its_documented_range(monkeypatch):
    """默认配置下每个随机参数都落在 `AugmentConfig` 给出的范围里，而且两端都取得到：固定种子调用 400 次，
    记录各步骤实际收到的参数。漂移 ±5 eV、半高宽 0.3~3.0 eV、信噪比 2~35、窗口保留比例 0.45~1、
    散射概率 0.05~0.35、散射轮数 2~5、散射归一因子 0.6~1、Tougaard 的 B 为 3~25、线性背景斜率 ±0.005、
    截距 0~0.02；损失函数的截止能量是 150 eV。两端各留 6/N 个范围的余量（N 是该参数的抽样次数）。"""
    from autoxps.sim import augment

    drawn = {name: [] for name in ("shift", "fwhm", "snr", "keep", "b", "slope", "offset", "e_max",
                                   "inelastic_prob", "events", "norm_factor")}

    def wrap(name, record):
        original = getattr(augment, name)

        def wrapper(*args, **kwargs):
            record(*args, **kwargs)
            return original(*args, **kwargs)
        monkeypatch.setattr(augment, name, wrapper)

    def linear(out, slope, offset):
        drawn["slope"].append(slope)
        drawn["offset"].append(offset)

    def scatter(out, loss, **options):
        drawn["inelastic_prob"].append(options["inelastic_prob"])
        drawn["events"].append(options["n_events"])
        drawn["norm_factor"].append(options["norm_factor"])

    wrap("shift_x", lambda out, shift, step: drawn["shift"].append(shift))
    wrap("broaden", lambda out, step, fwhm: drawn["fwhm"].append(fwhm))
    wrap("add_poisson_noise", lambda out, snr, rng: drawn["snr"].append(snr))
    wrap("window_mask", lambda out, rng, keep: drawn["keep"].append(keep))
    wrap("tougaard_background", lambda out, step, b: drawn["b"].append(b))
    wrap("add_linear_background", linear)
    wrap("build_loss", lambda gas, **options: drawn["e_max"].append(options["e_max"]))
    wrap("scatter_iterative", scatter)
    counts = np.full(701, 10.0)
    rng = np.random.default_rng(20261204)
    for _ in range(400):
        call(augment.augment_random, counts, STEP, rng)
    assert len(drawn["shift"]) == len(drawn["fwhm"]) == len(drawn["snr"]) == 400
    assert drawn["e_max"] == [150.0] * len(drawn["events"])
    assert set(drawn["events"]) == {2, 3, 4, 5}
    for name, low, high in (("shift", -5.0, 5.0), ("fwhm", 0.3, 3.0), ("snr", 2.0, 35.0),
                            ("keep", 0.45, 1.0), ("inelastic_prob", 0.05, 0.35), ("norm_factor", 0.6, 1.0),
                            ("b", 3.0, 25.0), ("slope", -0.005, 0.005), ("offset", 0.0, 0.02)):
        values = np.asarray(drawn[name])
        assert len(values) > 30 and ((low <= values) & (values <= high)).all(), name
        slack = 6 * (high - low) / len(values)
        assert low <= values.min() <= low + slack, name
        assert high - slack <= values.max() <= high, name


def test_augmentation_adds_the_tougaard_background_to_the_counts(monkeypatch):
    """Tougaard 背景是加到谱上、不是减：只保留这一步（其余可选步骤的概率为 0、不漂移不展宽、不加噪）时，
    结果等于（谱 + 背景）按最大值归一。半高宽取 0.05 eV：不足半个采样点，不展宽。"""
    from autoxps.sim import augment

    background = np.full(701, 3.0)
    monkeypatch.setattr(augment, "tougaard_background", lambda out, step, b: background)
    monkeypatch.setattr(augment, "add_poisson_noise", lambda out, snr, rng: out)
    cfg = augment.AugmentConfig(window_prob=0.0, shift_eV=(-1e-9, 1e-9), fwhm_eV=(0.05, 0.05 + 1e-7),
                                scatter_prob=0.0, tougaard_prob=1.0, linear_prob=0.0)
    counts = np.linspace(1.0, 2.0, 701)
    out = call(augment.augment_random, counts, STEP, np.random.default_rng(0), cfg)
    total = counts + background
    np.testing.assert_allclose(out, total / total.max(), rtol=1e-12, atol=0.0)


def test_augmentation_adds_the_linear_background_and_clips_negative_values_at_zero(monkeypatch):
    """线性背景也是加到谱上；斜率为负时它会把谱的一端压到零以下，背景这一步把负值截到 0——下限是 0 而不是 1，
    0 到 1 之间的值原样保留。只保留线性背景这一步（其余可选步骤的概率为 0、不漂移不展宽、不加噪）时，
    结果等于（谱 + 线性背景）在 0 处截断后按最大值归一。背景函数换成一条从 -2 升到 0 的直线。"""
    from autoxps.sim import augment

    background = np.linspace(-2.0, 0.0, 701)
    monkeypatch.setattr(augment, "add_linear_background", lambda out, slope, offset: out + background)
    monkeypatch.setattr(augment, "add_poisson_noise", lambda out, snr, rng: out)
    cfg = augment.AugmentConfig(window_prob=0.0, shift_eV=(-1e-9, 1e-9), fwhm_eV=(0.05, 0.05 + 1e-7),
                                scatter_prob=0.0, tougaard_prob=0.0, linear_prob=1.0)
    counts = np.linspace(1.0, 2.0, 701)
    out = call(augment.augment_random, counts, STEP, np.random.default_rng(0), cfg)
    total = np.maximum(counts + background, 0.0)
    assert (total == 0).sum() > 100 and ((total > 0) & (total < 1)).sum() > 100
    np.testing.assert_allclose(out, total / total.max(), rtol=1e-12, atol=0.0)


def test_augmentation_config_rejects_a_scatter_probability_above_one_and_ranges_whose_bounds_do_not_increase():
    """`AugmentConfig` 的两条校验各自要有本该被它拒绝的输入：散射概率必须在 [0, 1] 里，上界也要验——只验下界的话，
    把上界放宽的变异体查不出来；漂移、半高宽、信噪比、散射概率范围、Tougaard 的 B 这五个范围必须下限小于上限，
    上下限相等也不行。边界上的值（概率取 0 和 1）照常接受，报出的是哪一条错误信息也核对。"""
    from autoxps.sim import augment

    for value in (-0.5, 1.5):
        raises(ValueError, augment.AugmentConfig, scatter_prob=value, match=r"scatter_prob 需在 \[0,1\]")
    for name in ("shift_eV", "fwhm_eV", "snr", "scatter_p", "tougaard_b"):
        raises(ValueError, augment.AugmentConfig, **{name: (2.0, 1.0)}, match=f"{name} 需要 lo < hi")
        raises(ValueError, augment.AugmentConfig, **{name: (1.0, 1.0)}, match=f"{name} 需要 lo < hi")
    call(augment.AugmentConfig, scatter_prob=0.0)
    call(augment.AugmentConfig, scatter_prob=1.0)
