"""PyTorch 模型 / 数据集 / 训练测试。"""
import json
from operator import getitem
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from autoxps.core.model import XPSRegion
from autoxps.knowledge.library import ReferenceLibrary
from autoxps.ml.dataset import load_splits
from autoxps.ml.models import RegressionCNN, mc_predict
from autoxps.ml.predict import PhasePredictor, _validate_prediction
from autoxps.ml.train import train
from autoxps.sim.dataset import generate
from contracts import call, raises

REFS = Path(__file__).parents[1] / "data" / "references"


@pytest.fixture(scope="module")
def tiny_h5(tmp_path_factory):
    out = tmp_path_factory.mktemp("ds") / "tiny.h5"
    call(generate, call(ReferenceLibrary.load, REFS), n=64, seed=11, out_path=out)
    return out


def test_model_forward_simplex(tiny_h5):
    model = call(RegressionCNN, n_points=701, n_classes=3)
    x = torch.zeros(4, 1, 701)
    x[:, 0, 350] = 1.0
    out = call(model, x)
    assert out.shape == (4, 3)
    sums = out.sum(dim=1)
    assert torch.allclose(sums, torch.ones(4), atol=1e-5)
    assert (out >= 0).all()


def test_load_splits_sizes(tiny_h5):
    packed = call(load_splits, tiny_h5, seed=0)
    train_ds, val_ds, test_ds = call(getitem, packed, 0), call(getitem, packed, 1), call(getitem, packed, 2)
    assert len(train_ds) == 51  # 80%
    assert len(val_ds) == 6  # 10%
    assert len(test_ds) == 7  # 余数
    x, y = train_ds[0]
    assert x.shape == (1, 701)
    assert y.shape == (3,)


def test_load_splits_default_seed_deterministic(tiny_h5):
    a = call(load_splits, tiny_h5)
    b = call(load_splits, tiny_h5, seed=0)
    assert torch.equal(a[0].tensors[0], b[0].tensors[0])


def test_load_splits_content_preserved(tiny_h5):
    """三个划分的并集 = 全量数据（杀死切片边界变异）。"""
    import numpy as np

    with h5py.File(tiny_h5) as f:
        all_y = np.asarray(f["y"])
    parts = []
    for ds in call(load_splits, tiny_h5, seed=3):
        parts.append(ds.tensors[0].squeeze(1).numpy())
    combined = np.concatenate(parts)
    assert sorted(combined.flatten().tolist()) == sorted(all_y.flatten().tolist())


def test_load_splits_rejects_bad_frac(tiny_h5):
    raises(ValueError, load_splits, tiny_h5, frac=(0.8, 0.1, 1.1), match="比例")


def test_load_splits_asymmetric_frac_sizes(tiny_h5):
    """非对称比例的精确尺寸（杀死 frac 下标等价变异）。"""
    packed = call(load_splits, tiny_h5, seed=0, frac=(0.8, 0.15, 0.05))
    train_ds, val_ds, test_ds = call(getitem, packed, 0), call(getitem, packed, 1), call(getitem, packed, 2)
    assert len(train_ds) == 51
    assert len(val_ds) == 9  # int(64*0.15)
    assert len(test_ds) == 4  # 余数


def test_train_overfits_single_batch(tiny_h5, tmp_path):
    """单批过拟合：模型与训练循环正确性的强信号。"""
    from autoxps.ml.dataset import load_splits

    torch.manual_seed(0)
    model = call(RegressionCNN, n_points=701, n_classes=3)
    packed = call(load_splits, tiny_h5, seed=0)
    train_ds, _, _ = call(getitem, packed, 0), call(getitem, packed, 1), call(getitem, packed, 2)
    x, y = train_ds.tensors
    x, y = x[:8], y[:8]
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = torch.nn.L1Loss()
    for _ in range(150):
        opt.zero_grad()
        loss_fn(call(model, x), y).backward()
        opt.step()
    final = loss_fn(call(model, x), y).item()
    assert final < 0.05  # 三相 L1 总误差 < 0.05 即明确学到了


def test_train_saves_checkpoint_and_log(tiny_h5, tmp_path):
    model = call(RegressionCNN, n_points=701, n_classes=3)
    result = call(train,
        model, tiny_h5, epochs=10, batch_size=16, lr=1e-3, out_dir=tmp_path, seed=0
    )
    ckpt = json.loads((tmp_path / "best.json").read_text(encoding="utf-8"))
    assert ckpt["phases"] == ["Co metal", "Co3O4", "CoO"]
    assert (tmp_path / "best.pt").exists()
    assert (tmp_path / "log.csv").exists()
    assert result["best_epoch"] >= 0


def test_mc_predict_reports_uncertainty(tiny_h5):
    model = call(RegressionCNN, n_points=701, n_classes=3, p_dropout=0.5)
    model.eval()
    x = torch.rand(3, 1, 701)
    packed = call(mc_predict, model, x, n=16)
    mean, std = call(getitem, packed, 0), call(getitem, packed, 1)
    assert mean.shape == (3, 3) and std.shape == (3, 3)
    assert np.allclose(mean.sum(axis=1), 1.0, atol=1e-4)
    assert (std >= 0).all()
    assert std.max() > 0  # dropout 打开时应有不确度


def test_mc_predict_defaults_to_twenty_samples():
    model = torch.nn.Linear(4, 3)
    passes = []
    hook = model.register_forward_hook(lambda module, args, output: passes.append(output.shape[0]))
    try:
        mean, std = call(mc_predict, model, torch.ones(2, 4))
    finally:
        hook.remove()
    assert len(passes) == 20 and set(passes) == {2}
    assert mean.shape == (2, 3) and np.allclose(std, 0.0, atol=1e-6)  # 无 dropout：每次前向相同
    assert model.training is False  # 推理后恢复 eval


def test_predict_rejects_non_overlapping_region():
    """重叠守卫：区域能量轴与模型网格零重叠时报明确区间（防全零静默）。"""
    from autoxps.core.model import XPSRegion
    from autoxps.ml.predict import PhasePredictor
    from autoxps.paths import data_path

    pred = call(PhasePredictor.load, call(data_path, "models", "co2p"), call(data_path, "references"))
    c1s = call(XPSRegion, name="C1s", be=np.linspace(282.0, 296.0, 200),
                    counts=np.ones(200) * 100.0)
    raises(ValueError, pred.predict, c1s, match="不重叠")


def test_predict_normalizes_input_and_spectrum(monkeypatch):
    """predict 归一化锁定：CNN 输入峰值与 spectrum 字段峰值恒为 1。"""
    import numpy as np

    import autoxps.ml.predict as pred_mod
    from autoxps.core.model import XPSRegion
    from autoxps.knowledge.library import ReferenceLibrary
    from autoxps.ml.models import RegressionCNN
    from autoxps.ml.predict import PhasePredictor
    from autoxps.paths import data_path

    captured = {}

    def fake_mc(model, x, n=20):
        captured["x"] = x
        return np.full((1, 3), 1/3), np.ones((1, 3))

    monkeypatch.setattr(pred_mod, "mc_predict", fake_mc)
    lib = call(ReferenceLibrary.load, call(data_path, "references"))
    pred = call(PhasePredictor, call(RegressionCNN, len(lib.grid), 3), lib.phase_names, lib.grid)
    counts = (np.abs(np.sin(np.linspace(0, 3, len(lib.grid)))) * 500.0) + 10.0
    out = call(pred.predict, call(XPSRegion, name="Co2p", be=lib.grid, counts=counts))
    assert float(np.asarray(captured["x"]).max()) == pytest.approx(1.0)
    assert float(np.max(out["spectrum"])) == pytest.approx(1.0)
    assert out["fractions"].shape == (3,)


def _stub_predictor(monkeypatch, grid):
    """不加载真实模型的预测器：Monte Carlo 推理替换为固定输出，并记录每次调用的采样次数。"""
    import autoxps.ml.predict as predict_module

    samples = []

    def fake_mc(model, x, n=0):
        samples.append(n)
        return np.full((1, 2), .5), np.zeros((1, 2))

    monkeypatch.setattr(predict_module, "mc_predict", fake_mc)
    predictor = call(PhasePredictor, torch.nn.Linear(1, 1), ["A", "B"], np.asarray(grid, dtype=float))
    return predictor, samples


def _peaked_region(be):
    """首点最高、向高结合能衰减的谱：不全是零，也不平坦。"""
    be = np.asarray(be, dtype=float)
    return call(XPSRegion, "Co2p", be, 10. + 1000. * np.exp(-((be - be[0]) / .4) ** 2))


def test_predict_draws_twenty_monte_carlo_samples_by_default(monkeypatch):
    predictor, samples = _stub_predictor(monkeypatch, np.arange(770., 840.001, .1))
    assert isinstance(call(predictor.predict, _peaked_region(predictor.be_grid)), dict)
    assert samples == [20]


@pytest.mark.parametrize("be", [[800., 810., 820.], [740., 750., 760.]])
def test_predict_reports_both_energy_ranges_when_the_region_misses_the_grid(monkeypatch, be):
    predictor, samples = _stub_predictor(monkeypatch, [770., 780., 790.])
    region = call(XPSRegion, "Co2p", np.asarray(be), np.full(len(be), 100.))
    raises(ValueError, predictor.predict, region,
           match=rf"区域 {be[0]:.0f}~{be[-1]:.0f} eV 与模型网格 770~790 eV 不重叠")
    assert samples == []


STUB_GRID = np.array([770., 770.25, 770.5, 770.75, 771.])  # 步长 0.25 eV 可被二进制精确表示，边界无舍入


@pytest.mark.parametrize("be", [
    [771., 771.5, 772.],      # 只在模型网格上端相接：重采样后只有一个点有信号
    [770.875, 771.5, 772.],   # 上端重叠半个步长
    [769., 769.5, 770.],      # 只在下端相接
    [769., 770.125],          # 下端重叠半个步长
])
def test_predict_rejects_a_region_overlapping_less_than_one_grid_step(monkeypatch, be):
    """仅端点相接的区域此前会被静默预测：越界补零后谱几乎全零，输出与输入无关。"""
    predictor, samples = _stub_predictor(monkeypatch, STUB_GRID)
    raises(ValueError, predictor.predict, _peaked_region(be), match="不重叠")
    assert samples == []


@pytest.mark.parametrize("be", [
    [770.5, 770.75, 771.],          # 上端恰好一个步长
    [769.5, 770., 770.25],          # 下端恰好一个步长
    [769.9, 770.1, 770.3],          # 跨过下端，网格内多于一个步长
    [770.7, 770.9, 771.1],          # 跨过上端，网格内多于一个步长
])
def test_predict_accepts_a_region_overlapping_at_least_one_grid_step(monkeypatch, be):
    predictor, samples = _stub_predictor(monkeypatch, STUB_GRID)
    assert isinstance(call(predictor.predict, _peaked_region(be)), dict)
    assert samples == [20]


@pytest.mark.parametrize("mean,std", [
    (np.full((1, 1, 2), .5), np.zeros((1, 2))),
    (np.full((1, 2), .5), np.zeros((2, 1))),
])
def test_validation_rejects_a_wrong_shape_on_either_side(mean, std):
    raises(ValueError, _validate_prediction, mean, std, 2, match="相数不匹配")


@pytest.mark.parametrize("mean,message", [
    ([[1.5, 1.5]], "超出有效范围"),  # 先按单相越界报出，不落到"和不为 1"
    ([[.2, .3]], "之和不为 1"),
    ([[0., 0.]], "之和不为 1"),
])
def test_validation_names_which_rule_a_fraction_vector_breaks(mean, message):
    raises(ValueError, _validate_prediction, np.array(mean, dtype=float), np.zeros((1, len(mean[0]))),
           len(mean[0]), match=message)


def test_validation_accepts_pure_phase_and_zero_uncertainty_boundaries():
    """纯相（分数恰为 1 和 0）与零采样标准差都是合法输出，边界值不得被当成越界。"""
    call(_validate_prediction, np.array([[1., 0.]]), np.zeros((1, 2)), 2)
