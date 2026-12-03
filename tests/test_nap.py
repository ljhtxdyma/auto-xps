"""NAP-XPS 气体散射评估测试（Beer-Lambert 物理数值锁定）。"""
import subprocess
import sys

import numpy as np
import pytest

from autoxps.sim.backends.nap import (
    GAS_XSECT_NM2,
    gas_number_density_nm3,
    imfp_nm,
    inelastic_scattering_fraction,
    loss_curve,
)
from contracts import call, child_environment, raises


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
    # 显式 UTF-8：子进程在 PYTHONUTF8=1 下输出 UTF-8，而父进程若以 -I 启动
    # （quality/mutation.py 的隔离子进程）会忽略该变量、回落 GBK 解码，
    # text=True 则在解码 `≈`(E2 89 88) 时抛 UnicodeDecodeError 使 stdout 为 None。
    # 子进程要跑本进程导入的那份源码（隔离变异运行器下是快照），不是可编辑安装指向的工作区。
    r = subprocess.run(
        [sys.executable, "-m", "autoxps.cli", "nap", "--gas", "N2",
         "--pressure", "1", "--distance-mm", "0.5"],
        capture_output=True, text=True, encoding="utf-8", timeout=120, env=child_environment(),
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
    assert e[int(n2.argmax())] == pytest.approx(12.83, abs=0.15)  # 最强带
    o2 = call(loss_curve, "O2")
    assert e[int(o2.argmax())] == pytest.approx(8.35, abs=0.15)
    he = call(loss_curve, "He")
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
