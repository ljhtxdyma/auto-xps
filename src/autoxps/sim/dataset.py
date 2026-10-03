"""仿真数据集生成：参考谱组合 + 随机增强 → HDF5。"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from autoxps.knowledge.library import ReferenceLibrary
from autoxps.core.results import RAW_REFERENCE_BASIS
from autoxps.sim.augment import AugmentConfig, augment_random
from autoxps.sim.combine import combine, sample_fractions


def generate(
    library: ReferenceLibrary,
    n: int,
    seed: int,
    out_path: str | Path,
    cfg: AugmentConfig | None = None,
) -> Path:
    """生成 n 条仿真谱写入 HDF5，返回路径。

    文件结构：x (N,)、y (n,N) float32（max 归一）、labels (n,P) float32、
    attrs['meta'] = {"phases": [...], "step": ..., "augment": {...}}。
    """
    if n < 1:
        raise ValueError("n 至少为 1")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = cfg or AugmentConfig()
    rng = np.random.default_rng(seed)
    matrix = library.matrix()
    n_points = matrix.shape[1]
    step = float(library.grid[1] - library.grid[0])
    y = np.empty((n, n_points), dtype=np.float32)
    labels = np.empty((n, matrix.shape[0]), dtype=np.float32)
    for i in range(n):
        fractions = sample_fractions(rng, matrix.shape[0])
        clean = combine(matrix, fractions)
        y[i] = augment_random(clean, step, rng, cfg).astype(np.float32)
        labels[i] = fractions
    meta = {
        "schema_version": 1,
        "fraction_basis": RAW_REFERENCE_BASIS,
        "phases": library.phase_names,
        "step": step,
        "be_start": float(library.grid[0]),
        "be_stop": float(library.grid[-1]),
        "augment": cfg.__dict__,
    }
    with h5py.File(out_path, "w") as f:
        f.create_dataset("x", data=library.grid.astype(np.float32))
        f.create_dataset("y", data=y)
        f.create_dataset("labels", data=labels)
        f.attrs["meta"] = json.dumps(meta)
    return out_path
