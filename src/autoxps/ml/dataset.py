"""校验 HDF5 谱与标签，再以同一排列生成互斥的训练/验证/测试集。"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import TensorDataset

from autoxps.core.results import RAW_REFERENCE_BASIS

DATASET_SCHEMA_VERSION = 1


def _require(condition, message):
    if not condition:
        raise ValueError(f"训练数据无效：{message}")


def _split_fractions(frac):
    try:
        values = np.asarray(frac, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("切分比例必须为三个有限非负数") from exc
    _require(values.shape == (3,), "切分比例必须恰有三项")
    _require(np.isfinite(values).all() and np.all(values >= 0), "切分比例必须有限且非负")
    _require(np.isclose(values.sum(), 1., rtol=0, atol=1e-9), "切分比例之和必须为 1")
    return values


def _numeric_dataset(stream, name):
    _require(name in stream and isinstance(stream[name], h5py.Dataset), f"缺少数据集 {name}")
    values = np.asarray(stream[name])
    _require(values.dtype.kind in "iuf", f"{name} 必须为实数数组")
    with np.errstate(over="ignore", invalid="ignore"):
        values = values.astype(np.float32)
    _require(np.isfinite(values).all(), f"{name} 必须为有限且 float32 可表示的数值")
    return values


def _validate_arrays(grid, spectra, labels):
    _require(spectra.ndim == 2 and labels.ndim == 2, "y 与 labels 必须为二维数组")
    _require(spectra.shape[0] > 0 and spectra.shape[1] >= 2, "谱数组必须有样本和至少两个谱点")
    _require(labels.shape[0] == len(spectra) and labels.shape[1] > 0, "谱与标签样本数不匹配或相数为空")
    _require(np.all(spectra >= 0), "谱计数不允许负值")
    _validate_grid(grid, spectra.shape[1])
    _validate_labels(labels)


def _validate_grid(grid, n_points):
    _require(grid.shape == (n_points,), "x 网格维度或长度与谱不匹配")
    _require(np.all(np.diff(grid) > 0), "x 网格必须严格升序")


def _validate_labels(labels):
    _require(np.all((labels >= 0) & (labels <= 1)), "标签分数必须在 [0, 1] 内")
    _require(np.allclose(labels.sum(axis=1), 1., rtol=0, atol=1e-6), "标签各行分数之和必须为 1")


def _metadata(stream, n_classes):
    try:
        meta = json.loads(stream.attrs["meta"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("训练数据缺少有效的 meta JSON 元数据") from exc
    _require(isinstance(meta, dict), "meta 必须为对象")
    _validate_phases(meta.get("phases"), n_classes)
    _require(meta.get("fraction_basis", RAW_REFERENCE_BASIS) == RAW_REFERENCE_BASIS,
             "只支持 raw_reference 标签基准，不能将其他基准用于原参考系数训练")
    if "schema_version" in meta:
        _require(type(meta["schema_version"]) is int and meta["schema_version"] == DATASET_SCHEMA_VERSION,
                 "不支持的训练数据 schema_version")
    return meta


def _validate_phases(phases, n_classes):
    _require(isinstance(phases, list), "phases 必须为列表")
    _require(len(phases) == n_classes, "phases 相数与标签列数不匹配")
    _require(all(isinstance(name, str) and name.strip() for name in phases), "相名必须为非空字符串")
    _require(len(set(phases)) == len(phases), "相名不能重复")


def read_training_metadata(h5_path, n_classes):
    """无基准字段的本项目历史 H5 按原参考混合约定兼容，显式记录迁移来源。"""
    with h5py.File(h5_path, "r") as stream:
        meta = _metadata(stream, n_classes)
    return {"phases": meta["phases"], "fraction_basis": RAW_REFERENCE_BASIS,
            "dataset_basis_source": "explicit" if "fraction_basis" in meta else "legacy_assumed_raw_reference"}


def _read_arrays(h5_path):
    with h5py.File(h5_path, "r") as stream:
        grid, spectra, labels = [_numeric_dataset(stream, name) for name in ("x", "y", "labels")]
        _validate_arrays(grid, spectra, labels)
        _metadata(stream, labels.shape[1])
    return spectra, labels


def load_splits(
    h5_path: str | Path, seed: int = 0, frac=(0.8, 0.1, 0.1)
) -> tuple[TensorDataset, TensorDataset, TensorDataset]:
    """校验后按同一种子排列谱与标签，切分互不重叠（默认 80/10/10）。"""
    frac = _split_fractions(frac)
    spectra, labels = _read_arrays(h5_path)
    order = np.random.default_rng(seed).permutation(len(spectra))
    spectra, labels = spectra[order], labels[order]
    n_train = int(len(spectra) * frac[0])
    n_val = int(len(spectra) * frac[1])
    slices = (slice(0, n_train), slice(n_train, n_train + n_val), slice(n_train + n_val, None))
    return tuple(TensorDataset(torch.from_numpy(spectra[part]).unsqueeze(1),
                               torch.from_numpy(labels[part])) for part in slices)
