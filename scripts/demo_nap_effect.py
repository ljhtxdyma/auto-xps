"""演示：气体散射对 CNN 相定量的影响（回答"解谱与散射的关系"）。

结论（2026-09-03 实测，Co2p 0.20/0.78/0.02 配方）：
- 干净谱（真空测量）：CNN 偏差 0.03 —— 常规解谱不受气体散射影响；
- N2 1 mbar / 0.5 mm（单程散射 31.6%）：CNN 给 0.34/0.35/0.31，
  最大偏差 0.43 —— **重度散射下不校正的定量完全失真**。

即：真空 XPS 解谱确实"单纯"；NAP-XPS 数据必须先做散射校正再定量
（这正是上游 inelasticscattering 的核心用途——其算法族含逆向校正）。
"""
import autoxps._prelude  # noqa: F401
import numpy as np

from autoxps.core.model import XPSRegion
from autoxps.knowledge.library import ReferenceLibrary
from autoxps.ml.predict import PhasePredictor
from autoxps.paths import data_path
from autoxps.sim.backends.gas_scatter import scatter_iterative
from autoxps.sim.backends.nap import loss_curve


def main() -> None:
    lib = ReferenceLibrary.load(data_path("references"))
    pred = PhasePredictor.load(data_path("models", "co2p"), data_path("references"))
    matrix = lib.matrix()
    matrix = matrix / matrix.max(axis=1, keepdims=True)
    truth = np.array([0.20, 0.78, 0.02])
    clean = (matrix.T @ truth)
    clean = clean / clean.max()

    step = float(np.gradient(lib.grid).mean())
    loss = loss_curve("N2", step=step, e_max=60.0)
    p = 0.316  # N2 1 mbar / 0.5 mm 单程散射占比（nap 模块）
    scattered = scatter_iterative(clean, loss, inelastic_prob=p, n_events=12)

    def region(arr):
        return XPSRegion(name="Co2p", be=lib.grid, counts=np.maximum(arr, 1e-6) * 1000.0)

    print("真实配方        → {'Co metal': 0.20, 'Co3O4': 0.78, 'CoO': 0.02}\n")
    for tag, arr in (("干净谱（真空测量）", clean),
                     (f"N2 散射谱（1mbar/0.5mm，主信号剩 {1 - p:.0%}）", scattered)):
        out = pred.predict(region(arr))
        got = {k: round(float(v), 2) for k, v in zip(out["phases"], out["fractions"])}
        err = float(np.abs(np.array(list(got.values())) - truth).max())
        print(f"{tag:38s} → CNN {got}  最大偏差 {err:.2f}")


if __name__ == "__main__":
    main()
