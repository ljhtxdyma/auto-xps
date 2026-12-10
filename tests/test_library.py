"""参考谱库测试。"""
from pathlib import Path

import numpy as np
import pytest

from autoxps.core.model import XPSRegion
from autoxps.knowledge.library import ReferenceLibrary
from contracts import call, raises

REFS = Path(__file__).parents[1] / "data" / "references"


def test_load_co2p_phases():
    lib = call(ReferenceLibrary.load, REFS)
    assert set(lib.phase_names) == {"Co metal", "CoO", "Co3O4"}


def test_all_phases_share_grid():
    lib = call(ReferenceLibrary.load, REFS)
    grids = [lib.get(name).be for name in lib.phase_names]
    for g in grids[1:]:
        assert len(g) == len(grids[0])
        assert g[0] == pytest.approx(grids[0][0])
        assert g[-1] == pytest.approx(grids[0][-1])
    assert len(grids[0]) == 701
    assert abs(grids[0][1] - grids[0][0] - 0.1) < 1e-6  # 0.1 eV 步长


def test_get_missing_phase_raises():
    lib = call(ReferenceLibrary.load, REFS)
    raises(KeyError, lib.get, "NiO")


def test_load_empty_dir_raises(tmp_path):
    raises(ValueError, ReferenceLibrary.load, tmp_path, match="参考谱")


def test_matrix_stack_shape():
    """组合引擎用的 (P, N) 堆叠矩阵。"""
    lib = call(ReferenceLibrary.load, REFS)
    m = lib.matrix()
    assert m.shape == (3, 701)
    assert (m >= 0).all()


def test_inconsistent_grid_rejected(tmp_path):
    a = call(XPSRegion, name="Co2p A", be=np.arange(701) * 0.1, counts=np.ones(701))
    b = call(XPSRegion, name="Co2p B", be=np.arange(500) * 0.1, counts=np.ones(500))
    raises(ValueError, ReferenceLibrary, {"A": a, "B": b}, match="网格")


GRID = 780. + np.arange(5) * .1


def reference(be=GRID):
    return call(XPSRegion, "reference", np.asarray(be, dtype=float), np.ones(len(be)))


def test_phase_name_only_drops_an_orbital_prefix():
    """标签首词是轨道（含数字）时去掉它；其余标签原样保留，单词标签不能被删成空名。"""
    library = call(ReferenceLibrary, {"Co2p Co metal": reference(), "Co metal oxide": reference(),
                                "Co3O4": reference()})
    assert library.phase_names == ["Co metal", "Co metal oxide", "Co3O4"]


def test_labels_that_reduce_to_the_same_phase_are_rejected():
    pair = {"Co2p Co metal": reference(), "Co metal": reference()}
    raises(ValueError, ReferenceLibrary, pair, match="相名重复")


@pytest.mark.parametrize("offset,accepted", [(0., True), (1e-9, True), (1e-7, False), (.5, False)])
def test_reference_grids_must_agree_within_1e_8(offset, accepted):
    """网格一致性是绝对容差 1e-8 eV，不随结合能大小放宽。"""
    pair = {"A": reference(), "B": reference(GRID + offset)}
    if accepted:
        np.testing.assert_array_equal(call(ReferenceLibrary, pair).grid, GRID)
    else:
        raises(ValueError, ReferenceLibrary, pair, match="网格与库不一致")


@pytest.mark.parametrize("deviation,accepted", [
    ([0., 0., 0., 0., 0.], True),
    ([0., 0., 0., 9e-9, 9e-9], True),    # 步长偏 0.9e-8：在容差内
    ([0., 0., 0., 9e-9, -9e-9], False),  # 相邻两点反向各偏 0.9e-8：步长偏 1.8e-8，超出容差
])
def test_reference_grid_steps_must_be_uniform(deviation, accepted):
    """各点都与库网格相差不超过 1e-8 时，步长仍须一致到 1e-8（相邻点反向偏移合计超限即拒绝）。"""
    be = GRID + np.asarray(deviation)
    pair = {"A": reference(), "B": reference(be)}
    if accepted:
        assert call(ReferenceLibrary, pair).grid is pair["A"].be  # 库网格取第一条参考谱
    else:
        raises(ValueError, ReferenceLibrary, pair, match="等步长")


def test_two_point_reference_grid_is_uniform_by_definition():
    """只有两个能量点的参考谱只有一个步长，等步长检查必然通过；库网格就是这两个点。"""
    pair = {"A": reference([780., 790.]), "B": reference([780., 790.])}
    np.testing.assert_array_equal(call(ReferenceLibrary, pair).grid, [780., 790.])
