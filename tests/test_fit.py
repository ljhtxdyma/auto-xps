"""lmfit 精修引擎测试。"""
from pathlib import Path

import numpy as np
import pytest

from autoxps.core.model import XPSRegion
from autoxps.fit.backgrounds import shirley_background
from autoxps.fit.refine import RefineResult, refine
from autoxps.knowledge.library import ReferenceLibrary
from autoxps.sim.augment import broaden, shift_x

REFS = Path(__file__).parents[1] / "data" / "references"
STEP = 0.1


@pytest.fixture(scope="module")
def library():
    return ReferenceLibrary.load(REFS)


def test_shirley_flat_plus_tail():
    """平底 + 主峰 + 右侧损失阶跃 → 背景两端贴底、右侧到平台。"""
    y = np.ones(701) * 0.2
    y[300:320] += 5.0
    y[330:701] += 1.5  # 高 BE 侧损失平台
    bg = shirley_background(y, STEP)
    assert bg[0] == pytest.approx(0.2, abs=0.05)  # 左端贴原始底
    assert bg[-1] == pytest.approx(1.7, abs=0.15)  # 右端到平台
    assert bg[250] < bg[500]  # 主峰后抬升


def test_refine_recovers_known_mixture(library):
    grid = library.grid
    matrix = library.matrix()
    matrix = matrix / matrix.max(axis=1, keepdims=True)
    truth = np.array([0.2, 0.5, 0.3])
    clean = matrix.T @ truth
    clean = shift_x(broaden(clean, STEP, 0.6), 1.2, STEP)  # 已知漂移+展宽
    y = clean + 0.05 + 0.03 * np.linspace(0, 1, 701)  # 底与线性
    region = XPSRegion(name="synthetic", be=grid, counts=y * 1000.0)
    result = refine(region, library)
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
    region = XPSRegion(name="s2", be=grid, counts=(matrix.T @ truth) * 500)
    result = refine(region, library, init_fractions=np.array([0.5, 0.2, 0.3]))
    assert result is not None
    raw_truth = truth / library.matrix().max(axis=1)
    raw_truth /= raw_truth.sum()
    assert np.allclose(result.fractions, raw_truth, atol=0.05)


def test_refine_rejects_flat_region(library):
    grid = library.grid
    flat = XPSRegion(name="flat", be=grid, counts=np.full(701, 100.0))
    with pytest.raises(ValueError, match="平坦"):
        refine(flat, library)


def test_refine_result_is_simple_dictable(library):
    """RefineResult 的关键字段可直接用于 GUI/报告。"""
    matrix = library.matrix()
    matrix = matrix / matrix.max(axis=1, keepdims=True)
    region = XPSRegion(
        name="s3", be=library.grid, counts=(matrix.T @ [0.3, 0.4, 0.3]) * 300
    )
    r = refine(region, library)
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
    region = XPSRegion(name="narrow", be=be_narrow, counts=full[:500] * 100)
    result = refine(region, library)
    assert result is not None
    raw_truth = truth / library.matrix().max(axis=1)
    raw_truth /= raw_truth.sum()
    assert np.allclose(result.fractions, raw_truth, atol=0.08)
    assert result.model_curve.shape == grid.shape


def test_refine_rejects_tiny_overlap(library):
    grid = library.grid
    region = XPSRegion(
        name="tiny", be=grid[:30], counts=np.abs(np.random.default_rng(1).normal(10, 1, 30))
    )
    with pytest.raises(ValueError, match="重叠"):
        refine(region, library)
