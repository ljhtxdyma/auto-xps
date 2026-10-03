"""非法输入或失败计算不得产生看似有效的相分数与采样标准差。"""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from autoxps.core.model import XPSRegion
from autoxps.fit.refine import _build_params, refine
from autoxps.knowledge.library import ReferenceLibrary
from autoxps.ml.models import RegressionCNN, mc_predict
from autoxps.ml.predict import PhasePredictor
from autoxps.paths import data_path


@pytest.fixture(scope="module")
def predictor():
    return PhasePredictor.load(data_path("models", "co2p"), data_path("references"))


@pytest.mark.parametrize("value", [0., 100.])
def test_flat_partial_spectrum_cannot_become_a_peak_via_zero_padding(predictor, value):
    region = XPSRegion("Co2p", predictor.be_grid[30:200], np.full(170, value))
    with pytest.raises(ValueError, match="平坦|全零"):
        predictor.predict(region)
    with pytest.raises(ValueError, match="平坦|全零"):
        refine(region, predictor.library)


@pytest.mark.parametrize("n", [0, 1, -1, 2.5, True])
def test_mc_requires_two_or_more_samples(n):
    with pytest.raises(ValueError, match="至少 2"):
        mc_predict(torch.nn.Linear(2, 2), torch.ones(1, 2), n=n)


def test_dropout_state_is_restored_when_inference_raises():
    class BrokenModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dropout = torch.nn.Dropout(.5)
        def forward(self, value):
            assert self.dropout.training
            raise RuntimeError("inference failed")
    model = BrokenModel()
    with pytest.raises(RuntimeError, match="inference failed"):
        mc_predict(model, torch.ones(1, 2), n=2)
    assert not model.training and not model.dropout.training


@pytest.mark.parametrize("mean,std", [
    ([[1.]], [[.1]]), ([[np.nan,.5,.5]], [[.1,.1,.1]]),
    ([[.2,.3,.5]], [[np.inf,.1,.1]]), ([[-.1,.6,.5]], [[.1,.1,.1]]),
    ([[1.1,0.,0.]], [[.1,.1,.1]]), ([[.2,.3,.5]], [[-.1,.1,.1]]),
    ([[.2,.3,.1]], [[.1,.1,.1]]),
])
def test_invalid_model_output_is_rejected(predictor, monkeypatch, mean, std):
    from autoxps.ml import predict as module

    monkeypatch.setattr(module, "mc_predict", lambda *a, **k: (np.array(mean), np.array(std)))
    region = XPSRegion("Co2p", predictor.be_grid, predictor.library.matrix()[0])
    with pytest.raises(ValueError, match="模型输出"):
        predictor.predict(region)


@pytest.mark.parametrize("fractions", [[1.,0.], [np.nan,.5,.5], [-.1,.6,.5], [1.1,0.,0.], [0.,0.,0.]])
def test_invalid_initial_fractions_are_not_silently_clipped(fractions):
    with pytest.raises(ValueError, match="初始相分数"):
        _build_params(3, np.array(fractions), 3.)


@pytest.mark.parametrize("shift", [0., -1., np.inf, np.nan])
def test_invalid_shift_bounds_are_rejected(shift):
    with pytest.raises(ValueError, match="漂移"):
        _build_params(3, None, shift)


@pytest.mark.parametrize("failure", ["exception", "not_converged"])
def test_optimizer_failure_is_not_reported_as_a_refined_result(predictor, monkeypatch, failure):
    import lmfit

    def failed(*args, **kwargs):
        if failure == "exception":
            raise ValueError("optimization failed")
        return SimpleNamespace(success=False)
    monkeypatch.setattr(lmfit, "minimize", failed)
    region = XPSRegion("Co2p", predictor.be_grid, predictor.library.matrix()[0])
    assert refine(region, predictor.library) is None


def test_missing_model_and_wrong_phase_library_fail_explicitly(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        PhasePredictor.load(tmp_path, data_path("references"))
    (tmp_path / "best.json").write_text(json.dumps({"phases":["unknown"]}), encoding="utf-8")
    monkeypatch.setattr(torch, "load", lambda *a, **k: {})
    with pytest.raises(ValueError, match="相集"):
        PhasePredictor.load(tmp_path, data_path("references"))
