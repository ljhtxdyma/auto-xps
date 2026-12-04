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
    assert np.trapezoid(out, dx=STEP) == pytest.approx(1.0, rel=0.05)  # 面积守恒
    half = out.max() / 2
    above = out >= half
    width = above.sum() * STEP
    assert width == pytest.approx(fwhm, rel=0.3)


def test_poisson_noise_hits_target_snr():
    rng = np.random.default_rng(3)
    counts = 1000 * np.exp(-((np.arange(701) * STEP - 30) ** 2) / 8) + 10
    snr = 10.0
    noisy = call(add_poisson_noise, counts, snr, rng)
    residual = noisy - counts
    peak_zone = counts > counts.max() * 0.5  # 只在峰区度量（方差随计数变化）
    measured = counts.max() / residual[peak_zone].std()
    assert 0.6 * snr < measured < 1.6 * snr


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
