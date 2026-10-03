"""统一 XPS 数据模型。

约定：
- ``XPSRegion.be`` 内部统一存**升序**结合能（eV）；导入时遇到降序自动翻转。
- ``counts`` 为非负有限计数。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class XPSRegion:
    """一个 core level 区域的一条谱（单次扫描累加后的曲线）。"""

    name: str
    be: np.ndarray  # 升序结合能 (eV)
    counts: np.ndarray
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.be = np.asarray(self.be, dtype=float)
        self.counts = np.asarray(self.counts, dtype=float)
        self._validate_arrays()
        self._orient_ascending()

    def _validate_arrays(self) -> None:
        if self.be.ndim != 1 or self.counts.ndim != 1:
            raise ValueError("be 与 counts 必须是一维数组")
        if len(self.be) != len(self.counts):
            raise ValueError(f"be 与 counts 长度不一致: {len(self.be)} vs {len(self.counts)}")
        if len(self.be) < 2:
            raise ValueError("谱至少需要 2 个数据点")
        if not (np.all(np.isfinite(self.be)) and np.all(np.isfinite(self.counts))):
            raise ValueError("be 与 counts 必须全部为有限数值")
        if np.any(self.counts < 0):
            raise ValueError("counts 不允许负值")

    def _orient_ascending(self) -> None:
        diff = np.diff(self.be)
        if np.all(diff < 0):  # 降序 → 翻转为升序
            self.be = self.be[::-1]
            self.counts = self.counts[::-1]
        elif not np.all(diff > 0):
            raise ValueError("be 必须严格单调（升序或降序）")

    @property
    def n_points(self) -> int:
        return len(self.be)

    def resample_onto(self, be_grid: np.ndarray) -> "XPSRegion":
        """线性插值到给定升序网格，返回新 Region（越界处 0 填充）。"""
        be_grid = np.asarray(be_grid, dtype=float)
        counts = np.interp(
            be_grid,
            self.be,
            self.counts,
            left=0.0,
            right=0.0,
        )
        return XPSRegion(name=self.name, be=be_grid, counts=counts, meta=dict(self.meta))


@dataclass
class Sample:
    """一个样品：若干命名区域。"""

    name: str
    regions: list[XPSRegion] = field(default_factory=list)

    @property
    def region_names(self) -> list[str]:
        return [r.name for r in self.regions]

    def get(self, name: str) -> XPSRegion | None:
        for r in self.regions:
            if r.name == name:
                return r
        return None
