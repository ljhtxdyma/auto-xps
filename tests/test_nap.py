"""NAP-XPS 气体散射评估测试（Beer-Lambert 物理数值锁定）。"""
import math
import subprocess
import sys

import numpy as np
import pytest

from autoxps.sim.backends import nap
from autoxps.sim.backends.nap import (
    GAS_XSECT_NM2,
    LOSS_BANDS,
    gas_number_density_nm3,
    imfp_nm,
    inelastic_scattering_fraction,
    loss_curve,
)
from contracts import call, child_environment, raises, require


def test_number_density_ideal_gas():
    # 1 mbar / 300.15 K → n ≈ 2.414e-5 nm⁻³（P/kT 手算对照）
    assert call(gas_number_density_nm3, 1.0) == pytest.approx(2.4146e-5, rel=2e-3)
    # 线性：压强×5 → 密度×5
    assert call(gas_number_density_nm3, 5.0) == pytest.approx(5 * call(gas_number_density_nm3, 1.0))


def test_imfp_matches_typical_nap_conditions():
    # N2 @1 mbar：σn = 0.0315×2.4146e-5 → λ ≈ 1.315 mm（文献 ~1 mm 量级）
    assert call(imfp_nm, "N2", 1.0) / 1e6 == pytest.approx(1.315, rel=2e-3)
    # He 截面小 7 倍 → IMFP 长约 7 倍
    assert call(imfp_nm, "He", 1.0) / call(imfp_nm, "N2", 1.0) == pytest.approx(0.0315 / 0.0045, rel=1e-6)
    # IMFP ∝ 1/P
    assert call(imfp_nm, "N2", 2.0) == pytest.approx(call(imfp_nm, "N2", 1.0) / 2)


def test_scattering_fraction_typical_values():
    # N2 1 mbar、0.5 mm：p = 1 - exp(-0.3803) ≈ 0.316（NAP 典型 20~40%）
    assert call(inelastic_scattering_fraction, "N2", 1.0, 0.5) == pytest.approx(0.3163, rel=2e-3)
    # He 友好气体：5.3%
    assert call(inelastic_scattering_fraction, "He", 1.0, 0.5) == pytest.approx(0.0528, rel=2e-3)
    # 长距离饱和 → 趋近 1
    assert call(inelastic_scattering_fraction, "N2", 1.0, 100.0) > 0.999


def test_invalid_inputs_raise():
    for bad in (lambda: gas_number_density_nm3(-1), lambda: imfp_nm("Xe", 1.0),
                lambda: inelastic_scattering_fraction("N2", 1.0, 0.0),
                lambda: loss_curve("Ar")):
        raises(ValueError, bad)


def test_gas_table_and_loss_curves():
    assert set(GAS_XSECT_NM2) == {"He", "H2", "N2", "O2"}
    for gas in GAS_XSECT_NM2:
        loss = call(loss_curve, gas)
        assert (loss >= 0).all()
        assert loss.sum() == pytest.approx(1.0)
        assert len(loss) == len(np.arange(0.0, 40.0, 0.05))


def test_cli_nap_smoke():
    # 子进程由 child_environment() 固定用 UTF-8 输出，这里按 UTF-8 解码、无法解码的字节替换。
    # 父进程以 -I 启动时（quality/mutation.py 的隔离子进程）不认环境里的 PYTHONUTF8、按 GBK 解码；
    # 机器上没有这个变量时，不固定的话子进程又按 GBK 输出。两种情形下严格解码 `≈` 都会抛
    # UnicodeDecodeError，stdout 成了 None。
    # 子进程要跑本进程导入的那份源码（隔离变异运行器下是快照），不是可编辑安装指向的工作区。
    r = subprocess.run(
        [sys.executable, "-m", "autoxps.cli", "nap", "--gas", "N2",
         "--pressure", "1", "--distance-mm", "0.5"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, env=child_environment(),
    )
    assert r.returncode == 0
    assert "IMFP = 1.316 mm" in r.stdout and "31.6%" in r.stdout


def test_cli_nap_runs_under_strict_gbk_stdio_without_utf8_mode():
    result = subprocess.run([sys.executable, "-m", "autoxps.cli", "nap"],
                            capture_output=True, timeout=120,
                            env=child_environment(PYTHONUTF8="0", PYTHONIOENCODING="gbk:strict"))
    stdout = result.stdout.decode("gbk", errors="strict")
    stderr = result.stderr.decode("gbk", errors="strict")
    assert result.returncode == 0, stderr
    assert "nm^2" in stdout and "nm^-3" in stdout
    assert "IMFP = 1.316 mm" in stdout and "31.6%" in stdout
    assert "UnicodeEncodeError" not in stderr


def test_invalid_temperature_and_shape_locking():
    # 温度非正必须拒绝（此前仅压强路径被测）
    raises(ValueError, gas_number_density_nm3, 1.0, temperature_k=0.0)
    # 损失谱形状锁定：峰位与源数据一致（上游 scatterers.json）
    e = np.arange(0.0, 40.0, 0.05)
    n2 = call(loss_curve, "N2")
    require(n2.shape == e.shape, "损失谱应落在 0~40 eV、步长 0.05 eV 的默认能量损失轴上")  # 轴长变了就按断言报出，不是索引错位
    assert e[int(n2.argmax())] == pytest.approx(12.83, abs=0.15)  # 最强带
    o2 = call(loss_curve, "O2")
    require(o2.shape == e.shape, "损失谱应落在 0~40 eV、步长 0.05 eV 的默认能量损失轴上")
    assert e[int(o2.argmax())] == pytest.approx(8.35, abs=0.15)
    he = call(loss_curve, "He")
    require(he.shape == e.shape, "损失谱应落在 0~40 eV、步长 0.05 eV 的默认能量损失轴上")
    assert 22.5 <= e[int(he.argmax())] <= 24.5
    # 带间相对强度：N2 12.83 带强于 14.0 带
    def area(center, width=1.0):
        m = (e > center - width) & (e < center + width)
        return n2[m].sum()
    assert area(12.83) > area(14.0)
    # He 的损失都 >20 eV：低能区无强度
    assert n2[(e > 0) & (e < 5)].sum() < 0.02 * n2.sum()


def test_all_gas_xsect_locked_by_imfp():
    # 四种气体截面全部经 IMFP 数值锁定（σn⁻¹ @1 mbar 手算对照）
    expect_mm = {"He": 9.209, "H2": 3.453, "N2": 1.315, "O2": 1.404}
    for gas, mm in expect_mm.items():
        assert call(imfp_nm, gas, 1.0) / 1e6 == pytest.approx(mm, rel=1e-3), gas


# 上游 inelasticscattering（da549dde）data/scatterers.json 里各气体的全部高斯带 (位置 eV, 宽 eV, 强度)，
# 2026-12-05 逐值核对。LOSS_BANDS 只收录其中一部分：模块文档列明了省略的带。
UPSTREAM_GAUSS = {
    "He": [(21.09, 0.09, 0.0), (23.05, 0.2, 50.0), (24.8, 0.5, 30.0), (24.1, 0.3, 35.0), (26.3, 0.7, 25.0)],
    "H2": [(12.5, 0.45, 5.4), (14.6, 2.0, 6.0), (13.5, 0.4, 1.0), (19.5, 3.5, 3.0), (26.0, 5.0, 0.9),
           (18.0, 2.0, 0.5)],
    "N2": [(9.1, 1.0, 0.7), (12.83, 0.2, 8.01), (14.0, 0.2, 4.5), (15.9, 0.2, 1.9), (16.3, 0.15, 0.8),
           (13.4, 0.2, 1.5), (15.2, 0.2, 1.1), (17.3, 0.8, 2.3), (17.8, 0.7, 0.8), (22.0, 2.0, 3.0),
           (14.9, 1.0, 3.2), (18.5, 1.5, 4.0)],
    "O2": [(8.35, 0.55, 95.0), (16.2, 0.3, 8.0), (12.9, 0.4, 25.0), (14.1, 0.55, 25.0), (14.65, 0.4, 10.0),
           (7.0, 0.5, 6.0), (10.0, 0.2, 4.0), (11.0, 0.5, 2.0), (15.4, 0.4, 45.0), (17.0, 0.4, 30.0),
           (17.8, 0.3, 10.0), (19.0, 0.5, 15.0), (20.1, 0.5, 13.0), (22.0, 0.7, 17.0), (25.0, 2.5, 40.0),
           (30.4, 2.7, 12.0)],
}
# 模块文档声明未原样收录的高斯带：N₂ 的 5 条、O₂ 的 11 条，以及上游强度为 0 的 He 21.09 eV 带
# （见 REPLACED）。
OMITTED = {
    "He": {(21.09, 0.09, 0.0)},
    "H2": set(),
    "N2": {(14.9, 1.0, 3.2), (17.3, 0.8, 2.3), (17.8, 0.7, 0.8), (18.5, 1.5, 4.0), (22.0, 2.0, 3.0)},
    "O2": {(7.0, 0.5, 6.0), (10.0, 0.2, 4.0), (11.0, 0.5, 2.0), (15.4, 0.4, 45.0), (17.0, 0.4, 30.0),
           (17.8, 0.3, 10.0), (19.0, 0.5, 15.0), (20.1, 0.5, 13.0), (22.0, 0.7, 17.0), (25.0, 2.5, 40.0),
           (30.4, 2.7, 12.0)},
}
# He 21.09 eV 带上游的强度是 0，这里取 xpsdeeplearning 同名副本里的 1.0。
REPLACED = {"He": {(21.09, 0.09, 1.0)}}


def test_loss_bands_are_the_documented_subset_of_the_upstream_gaussians():
    """LOSS_BANDS 逐值等于模块文档声明的上游子集（Lorentz、Tougaard、真空激发分量未收录）。
    抄错一个数、多收或漏掉一条带都会报出。"""
    kept = {gas: sorted(bands) for gas, bands in LOSS_BANDS.items()}
    assert set(kept) == set(UPSTREAM_GAUSS)
    for gas, bands in kept.items():
        expected = sorted((set(UPSTREAM_GAUSS[gas]) - OMITTED[gas]) | REPLACED.get(gas, set()))
        assert bands == expected, gas


def test_loss_curve_stacks_gaussians_with_intensity_as_peak_height(monkeypatch):
    """每条带是以 width 为 σ、强度直接作峰高的高斯（不按面积归一化），叠加后归一化——与上游的
    面积归一化写法不同，见模块文档。10 eV 带与 20 eV 带的峰高比因此是 3 而不是 1.5。"""
    e = np.arange(0.0, 40.0, 0.05)
    monkeypatch.setattr(nap, "GAS_XSECT_NM2", {**GAS_XSECT_NM2, "Xe": 0.01})
    monkeypatch.setattr(nap, "LOSS_BANDS", {**LOSS_BANDS, "Xe": [(10.0, 2.0, 3.0), (20.0, 1.0, 1.0)]})
    raw = 3.0 * np.exp(-0.5 * ((e - 10.0) / 2.0) ** 2) + np.exp(-0.5 * ((e - 20.0) / 1.0) ** 2)
    assert raw[200] / raw[400] == pytest.approx(3.0, rel=1e-4)  # 面积归一化写法下这个比值是 1.5
    np.testing.assert_allclose(call(loss_curve, "Xe"), raw / raw.sum(), rtol=1e-12, atol=0.0)


def test_zero_total_guard_rejects_only_an_all_zero_table(monkeypatch):
    """全零守卫只拦总量为零的表：各带强度缩小到未归一化总量远小于 1 时损失函数照样有效、形状不变。"""
    scaled = [(pos, width, inten * 1e-9) for pos, width, inten in LOSS_BANDS["N2"]]
    monkeypatch.setattr(nap, "GAS_XSECT_NM2", {**GAS_XSECT_NM2, "Xe": 0.01})
    monkeypatch.setattr(nap, "LOSS_BANDS", {**LOSS_BANDS, "Xe": scaled})
    np.testing.assert_allclose(call(loss_curve, "Xe"), call(loss_curve, "N2"), rtol=1e-12, atol=0.0)
    monkeypatch.setattr(nap, "LOSS_BANDS", {**LOSS_BANDS, "Xe": [(10.0, 2.0, 0.0)]})
    raises(ValueError, loss_curve, "Xe", match="全零")


def test_gas_formulas_match_their_si_expressions_to_machine_precision():
    """换算链（mbar→Pa、m³→nm⁻³、mm→nm）逐项与模块文档公式的 SI 写法一致到机器精度。
    其余用例按 0.2% 的文献量级核对，查不出换算系数的细微偏差。"""
    k_b = 1.380649e-23  # J/K
    pressure, temperature, distance = 0.7, 350.0, 1.3  # mbar, K, mm
    density = pressure * 100.0 / (k_b * temperature) * 1e-27  # nm⁻³
    assert call(gas_number_density_nm3, pressure, temperature) == pytest.approx(density, rel=1e-12)
    for gas, xsect in GAS_XSECT_NM2.items():
        assert call(imfp_nm, gas, pressure, temperature) == pytest.approx(1.0 / (xsect * density), rel=1e-12)
        expected = -math.expm1(-xsect * density * distance * 1e6)
        assert call(inelastic_scattering_fraction, gas, pressure, distance, temperature) == (
            pytest.approx(expected, rel=1e-12)
        ), gas
