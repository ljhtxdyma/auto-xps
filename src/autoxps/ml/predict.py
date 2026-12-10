"""推理：任意 XPSRegion → 相分数（MC-Dropout 不确定性）。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from autoxps.core.model import XPSRegion
from autoxps.core.results import RAW_REFERENCE_BASIS
from autoxps.fit.refine import _is_flat
from autoxps.knowledge.library import ReferenceLibrary
from autoxps.ml.models import RegressionCNN, mc_predict


class PhasePredictor:
    """加载训练产物，对任意区域谱做相定量（保留参考库供精修用）。"""

    def __init__(
        self,
        model: RegressionCNN,
        phases: list[str],
        be_grid: np.ndarray,
        library: ReferenceLibrary | None = None,
    ) -> None:
        self.model = model
        self.model.eval()
        self.phases = phases
        self.be_grid = be_grid
        self.library = library

    @classmethod
    def load(cls, model_dir: str | Path, refs_dir: str | Path) -> "PhasePredictor":
        model_dir = Path(model_dir)
        summary = json.loads((model_dir / "best.json").read_text(encoding="utf-8"))
        if not isinstance(summary, dict) or summary.get("fraction_basis", RAW_REFERENCE_BASIS) != RAW_REFERENCE_BASIS:
            raise ValueError("模型元数据必须使用 raw_reference 系数基准")
        state = torch.load(model_dir / "best.pt", map_location="cpu", weights_only=True)
        lib = ReferenceLibrary.load(refs_dir)
        if lib.phase_names != summary["phases"]:
            raise ValueError("参考谱库相集与模型训练相集不一致")
        model = RegressionCNN(n_points=len(lib.grid), n_classes=len(lib.phase_names))
        model.load_state_dict(state)
        return cls(model, summary["phases"], lib.grid, library=lib)

    def predict(self, region: XPSRegion, n_mc: int = 20) -> dict:
        """返回 {phases, fractions, std, grid, spectrum}。

        重叠守卫：区域能量轴与模型网格的重叠不足一个网格步长时（含只在端点
        相接：resample 越界填 0 会把不相干区域静默变成全零谱）给出指明能量
        区间的明确报错。
        """
        low = max(region.be[0], self.be_grid[0])
        high = min(region.be[-1], self.be_grid[-1])
        if high - low < self.be_grid[1] - self.be_grid[0]:
            raise ValueError(
                f"区域 {region.be[0]:.0f}~{region.be[-1]:.0f} eV 与模型网格 "
                f"{self.be_grid[0]:.0f}~{self.be_grid[-1]:.0f} eV 不重叠"
            )
        resampled = region.resample_onto(self.be_grid)
        counts = resampled.counts
        peak = counts.max()
        if peak <= 0:
            raise ValueError("区域谱全零，无法预测")
        if _is_flat(region.counts):
            raise ValueError("区域谱平坦，无法估计相分数")
        x = torch.from_numpy((counts / peak).astype(np.float32)).view(1, 1, -1)
        mean, std = mc_predict(self.model, x, n=n_mc)
        _validate_prediction(mean, std, len(self.phases))
        return {
            "phases": self.phases,
            "fractions": mean[0],
            "std": std[0],
            "grid": self.be_grid,
            "spectrum": counts / peak,
        }


def _validate_prediction(mean, std, size) -> None:
    if np.shape(mean) != (1, size) or np.shape(std) != (1, size):
        raise ValueError("模型输出相数不匹配")
    if not (np.isfinite(mean).all() and np.isfinite(std).all()):
        raise ValueError("模型输出包含非有限数值")
    _validate_fraction_bounds(np.asarray(mean), np.asarray(std))


def _validate_fraction_bounds(mean, std) -> None:
    if np.any(mean < 0) or np.any(mean > 1) or np.any(std < 0):
        raise ValueError("模型输出分数或采样标准差超出有效范围")
    if not np.isclose(mean.sum(), 1., rtol=0, atol=1e-6):
        raise ValueError("模型输出相分数之和不为 1")
