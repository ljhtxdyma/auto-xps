"""训练循环：Adam + 逐元素 MAE + 早停 + 明确基准的最优权重。"""
from __future__ import annotations

import json
from numbers import Real
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from autoxps.ml.dataset import load_splits, read_training_metadata
from autoxps.ml.models import RegressionCNN

TRAINING_SCHEMA_VERSION = 1


def _model_device(model):
    for tensor in (*model.parameters(), *model.buffers()):
        return tensor.device
    return torch.device("cpu")


def _checked_predictions(model, x, y):
    predicted = model(x)
    if predicted.shape != y.shape:
        raise ValueError("模型输出维度与标签不匹配")
    if not torch.isfinite(predicted).all():
        raise ValueError("模型输出包含非有限数值")
    return predicted


def _mae(model: torch.nn.Module, loader: DataLoader) -> float:
    """所有样本、所有相的逐元素均值，末批大小不同也按元素数加权。"""
    model.eval()
    device = _model_device(model)
    total, count = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            total += (_checked_predictions(model, x, y) - y).abs().sum().item()
            count += y.numel()
    if count == 0:
        raise ValueError("验证集不能为空")
    return total / count


def _validate_options(epochs, batch_size, lr, patience):
    for name, value in (("epochs", epochs), ("batch_size", batch_size), ("patience", patience)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} 必须为正整数")
    _validate_learning_rate(lr)


def _validate_learning_rate(lr):
    if not isinstance(lr, Real) or isinstance(lr, (bool, np.bool_)):
        raise ValueError("lr 必须为有限正数")
    if not np.isfinite(lr) or lr <= 0:
        raise ValueError("lr 必须为有限正数")


def _training_inputs(h5_path, seed):
    train_ds, val_ds, _ = load_splits(h5_path, seed=seed)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError("训练集与验证集必须均非空，请增加数据样本数")
    meta = read_training_metadata(h5_path, train_ds.tensors[1].shape[1])
    return train_ds, val_ds, meta


def _train_epoch(model, loader, optimizer):
    model.train()
    device = _model_device(model)
    loss_fn = torch.nn.L1Loss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(_checked_predictions(model, x, y), y)
        if not torch.isfinite(loss):
            raise ValueError("训练损失非有限，未保存无效模型")
        loss.backward()
        optimizer.step()


def _fit(model, train_loader, val_loader, opt, epochs, patience, out_dir):
    best_mae, best_epoch, wait = float("inf"), -1, 0
    log_rows = []
    for epoch in range(epochs):
        _train_epoch(model, train_loader, opt)
        val_mae = _mae(model, val_loader)
        if not np.isfinite(val_mae):
            raise ValueError("验证误差非有限，未保存无效模型")
        log_rows.append((epoch, val_mae))
        print(f"epoch {epoch + 1}/{epochs}  val_mae={val_mae:.4f}", flush=True)
        if val_mae < best_mae - 1e-6:
            best_mae, best_epoch, wait = val_mae, epoch, 0
            torch.save(model.state_dict(), out_dir / "best.pt")
        else:
            wait += 1
            if wait >= patience:
                break
    return best_mae, best_epoch, log_rows


def _write_outputs(out_dir, metadata, best_mae, best_epoch, log_rows, n_train, n_val):
    summary = {**metadata, "schema_version": TRAINING_SCHEMA_VERSION,
               "metric_name": "mean_absolute_error", "metric_reduction": "element_mean",
               "best_val_mae": best_mae, "best_epoch": best_epoch,
               "n_train": n_train, "n_val": n_val,
               "val_mae_first": log_rows[0][1], "val_mae_last": log_rows[-1][1]}
    (out_dir / "best.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    text = "epoch,val_mae\n" + "".join(f"{epoch},{mae:.9g}\n" for epoch, mae in log_rows)
    (out_dir / "log.csv").write_text(text, encoding="utf-8")
    return summary


def train(
    model: RegressionCNN,
    h5_path: str | Path,
    epochs: int = 300,
    batch_size: int = 128,
    lr: float = 1e-3,
    patience: int = 30,
    out_dir: str | Path = "data/models",
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    """训练新模型；旧 H5 缺少基准字段时记录原参考约定的兼容来源。

    新 MAE 为所有相/样本的元素均值；历史 best.json 中的按样本 L1 不改写。
    """
    _validate_options(epochs, batch_size, lr, patience)
    train_ds, val_ds, metadata = _training_inputs(h5_path, seed)
    torch.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_mae, best_epoch, log_rows = _fit(model, train_loader, val_loader, opt, epochs, patience, out_dir)
    return _write_outputs(out_dir, metadata, best_mae, best_epoch, log_rows, len(train_ds), len(val_ds))
