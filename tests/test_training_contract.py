"""训练契约回归：成对分割、输入失败、指标单位与新旧元数据。"""
import contextlib
import inspect
import io
import json
from operator import getitem
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from autoxps.core.model import XPSRegion
from autoxps.ml.dataset import load_splits
from autoxps.ml.models import RegressionCNN
from autoxps.ml.predict import PhasePredictor
from autoxps.ml.train import _mae, _model_device, _train_epoch, train
from contracts import call, raises


def _arrays(n=20):
    ids = np.arange(n, dtype=np.float32)
    spectra = np.column_stack([ids + 1, ids + 11, ids + 21, ids + 31])
    labels = np.column_stack([(ids + 1) / (n + 2), np.full(n, 1 / (n + 2)),
                              (n - ids) / (n + 2)]).astype(np.float32)
    return np.arange(4, dtype=np.float32), spectra, labels


def _dataset(path, n=20, updates=None, meta=None):
    grid, spectra, labels = _arrays(n)
    arrays = {"x": grid, "y": spectra, "labels": labels}
    arrays.update(updates or {})
    metadata = {"phases": ["A", "B", "C"], "fraction_basis": "raw_reference", "schema_version": 1}
    if meta is not None:
        metadata = meta
    with h5py.File(path, "w") as stream:
        for key, value in arrays.items():
            if value is not None:
                stream.create_dataset(key, data=value)
        stream.attrs["meta"] = json.dumps(metadata)
    return path


def test_splits_keep_unique_row_ids_and_labels_paired_disjoint_and_complete(tmp_path):
    path = _dataset(tmp_path / "ids.h5")
    _, spectra, labels = _arrays()
    splits = call(load_splits, path, seed=17, frac=(.55, .25, .20))
    ids_by_split = []
    for split in splits:
        actual_spectra = split.tensors[0].squeeze(1).numpy()
        ids = (actual_spectra[:, 0] - 1).astype(int)
        np.testing.assert_array_equal(actual_spectra, spectra[ids])
        np.testing.assert_array_equal(split.tensors[1].numpy(), labels[ids])
        assert len(np.unique(ids)) == len(ids)
        ids_by_split.append(set(ids))
    assert [len(part) for part in ids_by_split] == [11, 5, 4]
    assert set.union(*ids_by_split) == set(range(20))
    assert not (ids_by_split[0] & ids_by_split[1] or ids_by_split[0] & ids_by_split[2]
                or ids_by_split[1] & ids_by_split[2])
    repeated = call(load_splits, path, seed=17, frac=(.55, .25, .20))
    for first, second in zip(splits, repeated):
        assert all(torch.equal(a, b) for a, b in zip(first.tensors, second.tensors))
    assert not torch.equal(splits[0].tensors[0], call(load_splits, path, seed=18, frac=(.55, .25, .20))[0].tensors[0])


@pytest.mark.parametrize("frac", [(.8, -.1, .3), (np.nan, .1, .9), (np.inf, 0, 0),
                                 (.8, .2), (.5, .2, .2, .1), (.8, .1, .2), "bad", None])
def test_splits_reject_invalid_ratios_before_opening_data(tmp_path, frac):
    raises(ValueError, load_splits, tmp_path / "does-not-exist.h5", frac=frac, match="比例")


def test_zero_size_split_is_legal_outside_training(tmp_path):
    splits = call(load_splits, _dataset(tmp_path / "all.h5"), frac=(1., 0., 0.))
    assert [len(part) for part in splits] == [20, 0, 0]


@pytest.mark.parametrize("updates,match", [
    ({"y": np.ones(20)}, "二维"), ({"labels": np.ones(20)}, "二维"),
    ({"y": np.empty((0, 4)), "labels": np.empty((0, 3))}, "样本"),
    ({"y": np.ones((20, 1))}, "谱点"), ({"labels": np.ones((19, 3))}, "样本数"),
    ({"labels": np.empty((20, 0))}, "相数"), ({"y": np.full((20, 4), -1.)}, "负值"),
    ({"x": [0., 1., 1., 3.]}, "升序"), ({"x": np.ones((2, 2))}, "网格"),
    ({"x": [0., 1.]}, "长度"), ({"y": None}, "缺少"),
    ({"y": np.full((20, 4), b"1")}, "实数"),
    ({"labels": np.tile([-.1, .6, .5], (20, 1))}, "分数"),
    ({"labels": np.tile([1.1, 0., 0.], (20, 1))}, r"必须在 \[0, 1\] 内"),  # 超界先于“之和”报出：两条消息都含“分数”
    ({"labels": np.full((20, 3), .2)}, "之和"),
])
def test_dataset_rejects_structural_and_physical_invalid_arrays(tmp_path, updates, match):
    raises(ValueError, load_splits, _dataset(tmp_path / "bad.h5", updates=updates), match=match)


@pytest.mark.parametrize("updates,meta,shapes", [
    ({"x": np.array([0., 1.], dtype=np.float32), "y": np.ones((20, 2), dtype=np.float32)},
     None, ((16, 1, 2), (16, 3))),
    ({"labels": np.ones((20, 1), dtype=np.float32)},
     {"phases": ["A"], "fraction_basis": "raw_reference", "schema_version": 1}, ((16, 1, 4), (16, 1))),
], ids=["two-points", "one-phase"])
def test_dataset_accepts_two_points_and_one_phase(tmp_path, updates, meta, shapes):
    """上一例覆盖了谱点数、相数下界之外的一侧；这里覆盖下界本身：恰好两个谱点、恰好一个相可以读取。"""
    packed = call(load_splits, _dataset(tmp_path / "smallest.h5", updates=updates, meta=meta))
    train, val, test = call(getitem, packed, 0), call(getitem, packed, 1), call(getitem, packed, 2)
    assert [len(part) for part in (train, val, test)] == [16, 2, 2]
    assert (tuple(train.tensors[0].shape), tuple(train.tensors[1].shape)) == shapes


@pytest.mark.parametrize("field", ["x", "y", "labels"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, 1e100])
def test_dataset_rejects_nonfinite_or_float32_overflow(tmp_path, field, value):
    arrays = dict(zip(("x", "y", "labels"), _arrays()))
    broken = arrays[field].astype(float)
    broken.flat[0] = value
    raises(ValueError, load_splits, _dataset(tmp_path / "bad.h5", updates={field: broken}), match="有限")


@pytest.mark.parametrize("meta,match", [
    ([], "对象"), ({}, "phases"), ({"phases": "A"}, "列表"),
    ({"phases": ["A", "B"]}, "相数"), ({"phases": ["A", "A", "C"]}, "重复"),
    ({"phases": ["A", " ", "C"]}, "非空"), ({"phases": ["A", 1, "C"]}, "非空"),
    ({"phases": ["A", "B", "C"], "fraction_basis": "peak_normalized_reference"}, "基准"),
    ({"phases": ["A", "B", "C"], "fraction_basis": None}, "基准"),
    ({"phases": ["A", "B", "C"], "schema_version": 2}, "schema"),
    ({"phases": ["A", "B", "C"], "schema_version": True}, "schema"),
])
def test_training_metadata_rejected_before_output_exists(tmp_path, meta, match):
    path = _dataset(tmp_path / "meta.h5", meta=meta)
    output = tmp_path / "model"
    raises(ValueError, train, torch.nn.Linear(4, 3), path, epochs=1, out_dir=output, match=match)
    assert not output.exists()


@pytest.mark.parametrize("value", [None, "invalid-json", "null"])
def test_missing_or_invalid_metadata_json_is_explicit(tmp_path, value):
    path = _dataset(tmp_path / "meta.h5")
    with h5py.File(path, "r+") as stream:
        del stream.attrs["meta"]
        if value is not None:
            stream.attrs["meta"] = value
    raises(ValueError, load_splits, path, match="meta")


@pytest.mark.parametrize("options,match", [
    ({"epochs": 0}, "epochs"), ({"epochs": True}, "epochs"), ({"epochs": 1.5}, "epochs"),
    ({"batch_size": 0}, "batch_size"), ({"batch_size": False}, "batch_size"),
    ({"patience": -1}, "patience"), ({"patience": 1.5}, "patience"),
    ({"lr": 0.}, "lr"), ({"lr": np.nan}, "lr"), ({"lr": np.inf}, "lr"),
    ({"lr": "0.1"}, "lr"), ({"lr": None}, "lr"), ({"lr": True}, "lr"), ({"lr": 1j}, "lr"),
])
def test_training_rejects_invalid_hyperparameters_before_io(tmp_path, options, match):
    output = tmp_path / "model"
    raises(ValueError, train, torch.nn.Linear(4, 3), tmp_path / "missing.h5", out_dir=output,
           match=match, **options)
    assert not output.exists()


@pytest.mark.parametrize("n", [1, 9])
def test_training_rejects_empty_train_or_validation_partition(tmp_path, n):
    output = tmp_path / "model"
    raises(ValueError, train,
           torch.nn.Linear(4, 3), _dataset(tmp_path / "small.h5", n=n), epochs=1, out_dir=output,
           match="均非空")
    assert not output.exists()


class Echo(torch.nn.Module):
    def forward(self, x):
        return x


def test_mae_is_per_element_and_weights_uneven_batches():
    predicted = torch.tensor([[.2, .3, .5], [.2, .3, .5], [.9, .05, .05]])
    target = torch.tensor([[.3, .3, .4], [.3, .3, .4], [.1, .45, .45]])
    expected = (0.2 + 0.2 + 1.6) / 9
    loader = DataLoader(TensorDataset(predicted, target), batch_size=2)
    assert call(_mae, Echo(), loader) == pytest.approx(expected)
    assert call(_mae, Echo(), DataLoader(TensorDataset(predicted[:1], target[:1]))) == pytest.approx(.2 / 3)


def test_mae_rejects_empty_loader():
    loader = DataLoader(TensorDataset(torch.empty(0, 3), torch.empty(0, 3)))
    raises(ValueError, _mae, Echo(), loader, match="不能为空")


def test_cpu_validation_moves_both_batch_tensors_and_uses_model_device(monkeypatch):
    model = torch.nn.Linear(4, 3).cpu()
    moved = []
    original = torch.Tensor.to

    def observe(tensor, *args, **kwargs):
        moved.append((tuple(tensor.shape), args[0]))
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", observe)
    data = TensorDataset(torch.ones(3, 4), torch.ones(3, 3) / 3)
    value = call(_mae, model, DataLoader(data, batch_size=2))
    assert np.isfinite(value)
    assert moved == [((2, 4), torch.device("cpu")), ((2, 3), torch.device("cpu")),
                     ((1, 4), torch.device("cpu")), ((1, 3), torch.device("cpu"))]
    buffered = Echo()
    buffered.register_buffer("marker", torch.zeros(1))
    assert call(_model_device, buffered) == torch.device("cpu")


@pytest.mark.parametrize("predicted,match", [(torch.ones(2, 2), "维度"),
                                           (torch.full((2, 3), float("nan")), "非有限")])
def test_validation_rejects_invalid_model_outputs(predicted, match):
    raises(ValueError, _mae,
           Echo(), DataLoader(TensorDataset(predicted, torch.ones(2, 3) / 3), batch_size=2),
           match=match)


def test_nonfinite_training_loss_is_rejected():
    model = torch.nn.Linear(1, 3)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.fill_(3e38)
    data = TensorDataset(torch.ones(2, 1), torch.full((2, 3), -3e38))
    raises(ValueError, _train_epoch,
           model, DataLoader(data, batch_size=2), torch.optim.Adam(model.parameters()),
           match="损失非有限")


@pytest.mark.parametrize("legacy", [False, True])
def test_actual_training_saves_reloadable_raw_model_and_metric_metadata(tmp_path, legacy):
    grid = np.linspace(0., 10., 21)
    matrix = np.array([np.exp(-((grid-center)/.8)**2) * scale
                       for center, scale in [(2., 2.), (5., 5.), (8., 1.)]])
    refs = tmp_path / "references"
    refs.mkdir()
    for name, curve in zip(("A", "B", "C"), matrix):
        np.savetxt(refs / f"{name}.txt", np.column_stack([grid, curve]), delimiter=",", header=name, comments="")
    _, _, labels = _arrays(20)
    spectra = labels @ matrix
    spectra /= spectra.max(axis=1, keepdims=True)
    metadata = {"phases": ["A", "B", "C"]}
    if not legacy:
        metadata.update(fraction_basis="raw_reference", schema_version=1)
    path = _dataset(tmp_path / "train.h5", updates={"x": grid, "y": spectra, "labels": labels}, meta=metadata)
    before = path.read_bytes()
    out = tmp_path / "model"
    summary = call(train, call(RegressionCNN, 21, 3), path, epochs=2, batch_size=7, out_dir=out, seed=7, device="cpu")
    persisted = json.loads((out / "best.json").read_text(encoding="utf-8"))
    assert persisted == summary
    assert summary["fraction_basis"] == "raw_reference" and summary["schema_version"] == 1
    assert summary["metric_name"] == "mean_absolute_error"
    assert summary["metric_reduction"] == "element_mean"
    assert summary["dataset_basis_source"] == ("legacy_assumed_raw_reference" if legacy else "explicit")
    assert summary["n_train"] == 16 and summary["n_val"] == 2
    restored = call(PhasePredictor.load, out, refs)
    packed = call(load_splits, path, seed=7)
    _, val, _ = call(getitem, packed, 0), call(getitem, packed, 1), call(getitem, packed, 2)
    assert call(_mae, restored.model, DataLoader(val, batch_size=1)) == pytest.approx(summary["best_val_mae"])
    prediction = call(restored.predict, call(XPSRegion, "test", grid, spectra[0]), n_mc=2)
    assert np.isfinite(call(getitem, prediction, "fractions")).all()
    assert (out / "log.csv").read_text().splitlines()[0] == "epoch,val_mae"
    assert path.read_bytes() == before


def _scripted_fit(tmp_path, monkeypatch, values, epochs, patience):
    """按脚本给出每轮的验证误差来驱动 _fit：最后一个值之后一直重复；不训练、不落盘。"""
    import autoxps.ml.train as train_module
    calls = []

    def validation(model, loader):
        calls.append(values[min(len(calls), len(values) - 1)])
        return calls[-1]

    saved = []
    monkeypatch.setattr(train_module, "_train_epoch", lambda model, loader, opt: None)
    monkeypatch.setattr(train_module, "_mae", validation)
    monkeypatch.setattr(train_module.torch, "save", lambda state, path: saved.append(Path(path).name))
    console = io.StringIO()
    with contextlib.redirect_stdout(console):
        result = call(train_module._fit, torch.nn.Linear(4, 3), None, None, None, epochs, patience, tmp_path)
    return result, saved, console.getvalue().splitlines()


def test_early_stopping_resets_after_each_improvement_and_reports_every_epoch(tmp_path, monkeypatch):
    (best_mae, best_epoch, rows), saved, console = _scripted_fit(
        tmp_path, monkeypatch, [3.0, 2.0, 2.5, 1.5, 1.5, 1.5, 9.0], epochs=20, patience=2)
    assert rows == [(0, 3.0), (1, 2.0), (2, 2.5), (3, 1.5), (4, 1.5), (5, 1.5)]  # 连续 2 轮无改进即停
    assert best_mae == 1.5 and best_epoch == 3
    assert saved == ["best.pt"] * 3  # 第 1、2、4 轮改进时各存一次
    assert console == [f"epoch {epoch + 1}/20  val_mae={mae:.4f}" for epoch, mae in rows]


def test_summary_and_log_report_first_best_and_last_validation_error(tmp_path):
    import autoxps.ml.train as train_module
    rows = [(0, 3.0), (1, 2.0), (2, 2.5), (3, 1.5)]
    summary = call(train_module._write_outputs, tmp_path, {"phases": ["A"]}, 1.5, 3, rows, 16, 2)
    assert summary["val_mae_first"] == 3.0 and summary["val_mae_last"] == 1.5
    assert summary["best_val_mae"] == 1.5 and summary["best_epoch"] == 3
    assert summary["n_train"] == 16 and summary["n_val"] == 2 and summary["phases"] == ["A"]
    written = (tmp_path / "best.json").read_text(encoding="utf-8")
    assert written == json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    assert (tmp_path / "log.csv").read_text(encoding="utf-8") == "epoch,val_mae\n0,3\n1,2\n2,2.5\n3,1.5\n"


def test_training_accepts_a_single_sample_validation_partition(tmp_path):
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(4, 3))
    out = tmp_path / "model"
    summary = call(train, model, _dataset(tmp_path / "twelve.h5", n=12), epochs=1, out_dir=out)
    assert summary["n_train"] == 9 and summary["n_val"] == 1
    assert summary["best_epoch"] == 0 and 0 <= summary["best_val_mae"]
    assert (out / "best.pt").exists()


def test_training_defaults_are_the_documented_hyperparameters():
    import autoxps.ml.train as train_module

    parameters = inspect.signature(train_module.train).parameters
    defaults = {name: parameters[name].default
                for name in ("epochs", "batch_size", "lr", "patience", "out_dir", "seed", "device")}
    assert defaults == {"epochs": 300, "batch_size": 128, "lr": 1e-3, "patience": 30,
                        "out_dir": "data/models", "seed": 0, "device": "cpu"}


@pytest.mark.parametrize("basis", ["peak_normalized_reference", "unknown", None, [], 1])
def test_predictor_rejects_explicit_wrong_basis_before_weight_io(tmp_path, basis):
    (tmp_path / "best.json").write_text(json.dumps({"phases": ["A"], "fraction_basis": basis}), encoding="utf-8")
    raises(ValueError, PhasePredictor.load, tmp_path, tmp_path / "missing-refs", match="基准")
    assert not (tmp_path / "best.pt").exists()


def test_builtin_legacy_checkpoint_still_loads():
    from autoxps.paths import data_path

    restored = call(PhasePredictor.load, call(data_path, "models", "co2p"), call(data_path, "references"))
    assert call(getattr, restored, "phases") == ["Co metal", "Co3O4", "CoO"]
