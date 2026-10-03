"""参考谱库测试。"""
from pathlib import Path

import pytest

from autoxps.knowledge.library import ReferenceLibrary

REFS = Path(__file__).parents[1] / "data" / "references"


def test_load_co2p_phases():
    lib = ReferenceLibrary.load(REFS)
    assert set(lib.phase_names) == {"Co metal", "CoO", "Co3O4"}


def test_all_phases_share_grid():
    lib = ReferenceLibrary.load(REFS)
    grids = [lib.get(name).be for name in lib.phase_names]
    for g in grids[1:]:
        assert len(g) == len(grids[0])
        assert g[0] == pytest.approx(grids[0][0])
        assert g[-1] == pytest.approx(grids[0][-1])
    assert len(grids[0]) == 701
    assert abs(grids[0][1] - grids[0][0] - 0.1) < 1e-6  # 0.1 eV 步长


def test_get_missing_phase_raises():
    lib = ReferenceLibrary.load(REFS)
    with pytest.raises(KeyError):
        lib.get("NiO")


def test_load_empty_dir_raises(tmp_path):
    with pytest.raises(ValueError, match="参考谱"):
        ReferenceLibrary.load(tmp_path)


def test_matrix_stack_shape():
    """组合引擎用的 (P, N) 堆叠矩阵。"""
    lib = ReferenceLibrary.load(REFS)
    m = lib.matrix()
    assert m.shape == (3, 701)
    assert (m >= 0).all()


def test_inconsistent_grid_rejected(tmp_path):
    import numpy as np

    from autoxps.core.model import XPSRegion

    a = XPSRegion(name="Co2p A", be=np.arange(701) * 0.1, counts=np.ones(701))
    b = XPSRegion(name="Co2p B", be=np.arange(500) * 0.1, counts=np.ones(500))
    with pytest.raises(ValueError, match="网格"):
        ReferenceLibrary({"A": a, "B": b})
