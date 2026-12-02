"""数据集生成器测试。"""
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from autoxps.knowledge.library import ReferenceLibrary
from autoxps.sim.dataset import generate
from contracts import call, raises

REFS = Path(__file__).parents[1] / "data" / "references"


def _load():
    return call(ReferenceLibrary.load, REFS)


def test_generate_shapes_and_reproducibility(tmp_path):
    out1 = tmp_path / "ds1.h5"
    out2 = tmp_path / "ds2.h5"
    call(generate, _load(), n=64, seed=7, out_path=out1)
    call(generate, _load(), n=64, seed=7, out_path=out2)
    with h5py.File(out1) as f1, h5py.File(out2) as f2:
        assert np.array_equal(f1["y"][()], f2["y"][()])
        assert np.array_equal(f1["labels"][()], f2["labels"][()])
        assert f1["y"].shape == (64, 701)
        assert f1["labels"].shape == (64, 3)
        labels = f1["labels"][()]
        assert np.allclose(labels.sum(axis=1), 1.0)
        assert (f1["y"][()] >= 0).all()
        assert np.allclose(f1["y"][()].max(axis=1), 1.0)  # 每条 max 归一
        meta = json.loads(f1.attrs["meta"])
        assert meta["phases"] == ["Co metal", "Co3O4", "CoO"]
        assert meta["fraction_basis"] == "raw_reference"
        assert meta["schema_version"] == 1


def test_generate_bad_n(tmp_path):
    raises(ValueError, generate, _load(), n=0, seed=1, out_path=tmp_path / "x.h5", match="n")


def test_generate_single_sample_and_meta(tmp_path):
    out = tmp_path / "one.h5"
    call(generate, _load(), n=1, seed=2, out_path=out)
    with h5py.File(out) as f:
        assert f["y"].shape[0] == 1
        meta = json.loads(f.attrs["meta"])
        assert meta["step"] == pytest.approx(0.1)  # 网格步长（杀死 +/下标变异）
        assert meta["be_start"] == pytest.approx(770.0)
        assert meta["be_stop"] == pytest.approx(840.0)


def test_generate_speed(tmp_path):
    import time

    t0 = time.time()
    call(generate, _load(), n=200, seed=3, out_path=tmp_path / "speed.h5")
    assert time.time() - t0 < 10  # 200 条应在秒级（50k 外推可接受）
