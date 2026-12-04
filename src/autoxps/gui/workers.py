"""后台分析线程：GUI 不被推理/拟合阻塞。

流水线：CNN 相定量（MC-Dropout）→ lmfit 包络精修（以 CNN 分数为初值）。
"""
from __future__ import annotations

from PySide6.QtCore import QThread, Signal

from autoxps.core.model import XPSRegion
from autoxps.core.processing import MAX_SHIFT_EV, MC_SAMPLES, processing_record
from autoxps.fit.refine import refine
from autoxps.ml.predict import PhasePredictor


class AnalysisWorker(QThread):
    """对单个区域跑完整分析，完成时发 finished_ok(dict) / failed(str)。"""

    finished_ok = Signal(dict)
    failed = Signal(str)
    progress = Signal(str)

    def __init__(self, predictor: PhasePredictor, region: XPSRegion, parent=None) -> None:
        super().__init__(parent)
        self._predictor = predictor
        self._region = region

    def run(self) -> None:  # QThread 入口
        self.progress.emit(f"[分析中] {self._region.name}：CNN 推理…")
        try:
            result = self._predictor.predict(self._region, n_mc=MC_SAMPLES)
        except Exception as exc:  # noqa: BLE001 —— 线程边界统一报错
            self.failed.emit(f"CNN 分析失败: {exc}")
            return
        if self.isInterruptionRequested():
            return
        self.progress.emit(f"[分析中] {self._region.name}：拟合精修…")
        result["refined"] = self._safe_refine(result["fractions"])
        if self.isInterruptionRequested():
            return
        # 变换链记录使用与上面两次调用相同的采样次数和漂移范围，记录的即实际用的。
        result["processing"] = processing_record(
            self._region, self._predictor.be_grid, refined=result["refined"])
        result["_source_region"] = self._region
        self.finished_ok.emit(result)

    def _safe_refine(self, init_fractions):
        if self._predictor.library is None:
            return None
        try:
            return refine(self._region, self._predictor.library, init_fractions=init_fractions,
                          max_shift=MAX_SHIFT_EV, cancel_requested=self.isInterruptionRequested)
        except Exception:  # noqa: BLE001 —— 精修失败不阻塞 CNN 结果
            return None
