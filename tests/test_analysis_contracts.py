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
from contracts import call, raises


@pytest.fixture(scope="module")
def predictor():
    return call(PhasePredictor.load, call(data_path, "models", "co2p"), call(data_path, "references"))


@pytest.mark.parametrize("value", [0., 100.])
def test_flat_partial_spectrum_cannot_become_a_peak_via_zero_padding(predictor, value):
    region = call(XPSRegion, "Co2p", predictor.be_grid[30:200], np.full(170, value))
    raises(ValueError, predictor.predict, region, match="平坦|全零")
    raises(ValueError, refine, region, predictor.library, match="平坦|全零")


@pytest.mark.parametrize("n", [0, 1, -1, 2.5, True])
def test_mc_requires_two_or_more_samples(n):
    raises(ValueError, mc_predict, torch.nn.Linear(2, 2), torch.ones(1, 2), n=n, match="至少 2")


def test_dropout_state_is_restored_when_inference_raises():
    class BrokenModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dropout = torch.nn.Dropout(.5)
        def forward(self, value):
            assert self.dropout.training
            raise RuntimeError("inference failed")
    model = BrokenModel()
    raises(RuntimeError, mc_predict, model, torch.ones(1, 2), n=2, match="inference failed")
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
    region = call(XPSRegion, "Co2p", predictor.be_grid, predictor.library.matrix()[0])
    raises(ValueError, predictor.predict, region, match="模型输出")


@pytest.mark.parametrize("fractions", [[1.,0.], [np.nan,.5,.5], [-.1,.6,.5], [1.1,0.,0.], [0.,0.,0.]])
def test_invalid_initial_fractions_are_not_silently_clipped(fractions):
    raises(ValueError, _build_params, 3, np.array(fractions), 3., match="初始相分数")


@pytest.mark.parametrize("shift", [0., -1., np.inf, np.nan])
def test_invalid_shift_bounds_are_rejected(shift):
    raises(ValueError, _build_params, 3, None, shift, match="漂移")


def test_initial_fractions_are_held_away_from_pure_phases_before_normalising():
    params = call(_build_params, 3, np.array([1.0, 0.0, 0.0]), 3.0)
    assert params["f0"].value == pytest.approx(0.99 / 1.01) and params["f1"].value == pytest.approx(0.01 / 1.01)
    assert (params["shift_eV"].min, params["shift_eV"].max) == (-3.0, 3.0)
    assert params["f_last"].expr == "1 - (f0 + f1)"


@pytest.mark.parametrize("failure", ["exception", "not_converged"])
def test_optimizer_failure_is_not_reported_as_a_refined_result(predictor, monkeypatch, failure):
    import lmfit

    def failed(*args, **kwargs):
        if failure == "exception":
            raise ValueError("optimization failed")
        return SimpleNamespace(success=False)
    monkeypatch.setattr(lmfit, "minimize", failed)
    region = call(XPSRegion, "Co2p", predictor.be_grid, predictor.library.matrix()[0])
    assert call(refine, region, predictor.library) is None


def test_missing_model_and_wrong_phase_library_fail_explicitly(tmp_path, monkeypatch):
    raises(FileNotFoundError, PhasePredictor.load, tmp_path, call(data_path, "references"))
    (tmp_path / "best.json").write_text(json.dumps({"phases":["unknown"]}), encoding="utf-8")
    monkeypatch.setattr(torch, "load", lambda *a, **k: {})
    raises(ValueError, PhasePredictor.load, tmp_path, call(data_path, "references"), match="相集")


@pytest.mark.parametrize("name", ["NOTICE", "NOTICE.txt", "notice.txt", "Notice.TXT"])
def test_reference_library_skips_notice_files_whatever_their_case(tmp_path, name):
    """参考谱目录里的 NOTICE 说明文件不论大小写、带不带扩展名都不当作参考谱。此前只有大写开头的
    NOTICE 被跳过，小写的 notice.txt 会被当成谱去解析，整个参考库因此加载失败。"""
    (tmp_path / "A oxide.txt").write_text("A oxide\n780 10\n781 20\n782 10\n", encoding="utf-8")
    (tmp_path / name).write_text("Source: reference spectrum notice\nLicense: Apache-2.0\n", encoding="utf-8")
    library = call(ReferenceLibrary.load, tmp_path)
    assert library.phase_names == ["A oxide"]
    np.testing.assert_allclose(call(library.get, "A oxide").counts, [10.0, 20.0, 10.0])
