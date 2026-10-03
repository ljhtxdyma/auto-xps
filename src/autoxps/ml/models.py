"""PyTorch 相定量 CNN（xpsdeeplearning RegressionCNN 的移植，Apache-2.0 思路）。

结构：三支并行多尺度卷积(k=5/10/15) → 级联 → 两级卷积 → 平均池化 →
Dropout → Linear(4000, ReLU) → Linear(P, Sigmoid) → 单纯形归一化。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RegressionCNN(nn.Module):
    """输入 (B, 1, N)，输出 (B, P) 相分数（和为 1）。

    与 xpsdeeplearning 原版差异：隐层宽度做成参数（默认 512，原版 4000）——
    三相问题无需 13.8M 参数，CPU 训练速度提升约一个量级。
    """

    def __init__(
        self, n_points: int, n_classes: int, p_dropout: float = 0.2, hidden: int = 512
    ) -> None:
        super().__init__()
        self.branch_a = nn.Conv1d(1, 12, kernel_size=5, padding=2)
        self.branch_b = nn.Conv1d(1, 12, kernel_size=10)  # 偶核非对称填充见 forward
        self.branch_c = nn.Conv1d(1, 12, kernel_size=15, padding=7)
        self.conv2 = nn.Conv1d(36, 10, kernel_size=5)
        self.conv3 = nn.Conv1d(10, 10, kernel_size=5)
        pooled = (n_points - 8) // 2  # 两级 valid 卷积后平均池化 2
        self.dropout = nn.Dropout(p_dropout)
        self.fc1 = nn.Linear(10 * pooled, hidden)
        self.fc2 = nn.Linear(hidden, n_classes)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xb = self.act(self.branch_b(F.pad(x, (4, 5))))  # TF SAME 等效（偶核右侧多填）
        z = torch.cat(
            [self.act(self.branch_a(x)), xb, self.act(self.branch_c(x))],
            dim=1,
        )
        z = self.act(self.conv2(z))
        z = self.act(self.conv3(z))
        z = torch.avg_pool1d(z, kernel_size=2)
        z = z.flatten(start_dim=1)
        z = self.dropout(self.act(self.fc1(z)))
        out = torch.sigmoid(self.fc2(z))
        return out / out.sum(dim=1, keepdim=True).clamp_min(1e-8)


def mc_predict(
    model: nn.Module, x: torch.Tensor, n: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """MC-Dropout 推理：保持 dropout 激活，跑 n 次取均值±std。"""
    if type(n) is not int or n < 2:
        raise ValueError("MC 采样次数必须是至少 2 的整数，才能估计采样标准差")
    model.eval()

    def keep_dropout(m: nn.Module) -> None:
        if isinstance(m, nn.Dropout):
            m.train()

    model.apply(keep_dropout)
    try:
        with torch.no_grad():
            samples = torch.stack([model(x) for _ in range(n)])  # (n, B, P)
    finally:
        model.eval()
    mean = samples.mean(dim=0).numpy()
    std = samples.std(dim=0).numpy()
    return mean, std
