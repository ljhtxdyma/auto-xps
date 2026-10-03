"""参考谱库：相名 → 参考谱。

文件格式：xpsdeeplearning 参考谱两列文本（首行标签行 = 相名）。
相名顺序固定为排序序，保证标签向量一致性。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from autoxps.core.importers.text import read_two_column
from autoxps.core.model import XPSRegion


def _phase_name(label: str) -> str:
    """去掉标签中的轨道前缀（``Co2p Co metal`` → ``Co metal``）。"""
    parts = label.split()
    if len(parts) >= 2 and any(c.isdigit() for c in parts[0]):
        return " ".join(parts[1:])
    return label


class ReferenceLibrary:
    """一组共享能量网格的参考相谱。"""

    def __init__(self, regions: dict[str, XPSRegion]) -> None:
        if not regions:
            raise ValueError("参考谱库为空")
        regions = self._canonical_regions(regions)
        self._regions = regions
        self._grid = self._validated_grid(regions)

    @staticmethod
    def _canonical_regions(regions):
        result = {}
        for label, region in regions.items():
            name = _phase_name(label)
            if name in result:
                raise ValueError(f"参考谱相名重复: {name}")
            result[name] = region
        return result

    @staticmethod
    def _validated_grid(regions: dict[str, XPSRegion]) -> np.ndarray:
        grid = next(iter(regions.values())).be
        for name, r in regions.items():
            if len(r.be) != len(grid) or not np.allclose(r.be, grid, rtol=0., atol=1e-8):
                raise ValueError(f"参考谱 {name} 能量网格与库不一致")
            steps = np.diff(r.be)
            if not np.allclose(steps, steps[0], rtol=1e-8, atol=1e-8):
                raise ValueError(f"参考谱 {name} 能量网格必须为等步长")
        return grid

    @classmethod
    def load(cls, directory: str | Path) -> "ReferenceLibrary":
        """加载目录下全部两列参考谱（首行标签为相名）。"""
        directory = Path(directory)
        files = sorted(
            f
            for f in directory.glob("*.txt")
            if f.name.lower() != "notice" and not f.name.startswith("NOTICE")
        )
        if not files:
            raise ValueError(f"目录 {directory} 中没有参考谱（*.txt）")
        regions: dict[str, XPSRegion] = {}
        for f in files:
            region = read_two_column(f)[0]
            if region.name in regions:
                raise ValueError(f"参考谱相名重复: {region.name}（{f.name}）")
            regions[region.name] = region
        return cls(regions)

    @property
    def phase_names(self) -> list[str]:
        return sorted(self._regions)

    @property
    def grid(self) -> np.ndarray:
        return self._grid

    def get(self, phase: str) -> XPSRegion:
        return self._regions[phase]

    def matrix(self) -> np.ndarray:
        """返回 (P, N) 堆叠谱矩阵，行序 = phase_names。"""
        return np.vstack([self._regions[p].counts for p in self.phase_names])
