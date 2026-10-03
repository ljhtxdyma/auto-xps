"""AutoXPS 命令行入口。

用法：
    python -m autoxps.cli simulate --n 50000 --out data/datasets/co2p.h5
    python -m autoxps.cli train --data data/datasets/co2p.h5 --epochs 100
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoxps.paths import data_path

DEFAULT_REFS = data_path("references")


def cmd_simulate(args: argparse.Namespace) -> None:
    import h5py

    from autoxps.knowledge.library import ReferenceLibrary
    from autoxps.sim.dataset import generate

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lib = ReferenceLibrary.load(args.refs)
    path = generate(lib, n=args.n, seed=args.seed, out_path=out)
    with h5py.File(path) as f:
        print(f"已生成 {len(f['y'])} 条 → {path}（相: {json.loads(f.attrs['meta'])['phases']}）")


def cmd_train(args: argparse.Namespace) -> None:
    import h5py

    from autoxps.ml.models import RegressionCNN
    from autoxps.ml.train import train

    with h5py.File(args.data, "r") as f:
        n_points = f["y"].shape[1]
        n_classes = f["labels"].shape[1]
    model = RegressionCNN(n_points=n_points, n_classes=n_classes)
    result = train(
        model,
        args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        out_dir=args.out,
        seed=args.seed,
    )
    print(f"训练完成: best val MAE={result['best_val_mae']:.4f} @ epoch {result['best_epoch']}")
    print(f"模型 → {Path(args.out) / 'best.pt'}")


def cmd_nap(args: argparse.Namespace) -> None:
    """NAP-XPS 气体散射评估：IMFP / 单程非弹性散射占比。"""
    from autoxps.sim.backends.nap import (
        GAS_XSECT_NM2,
        gas_number_density_nm3,
        imfp_nm,
        inelastic_scattering_fraction,
    )

    lam = imfp_nm(args.gas, args.pressure, args.temperature)
    frac = inelastic_scattering_fraction(
        args.gas, args.pressure, args.distance_mm, args.temperature
    )
    n = gas_number_density_nm3(args.pressure, args.temperature)
    print(f"气体 {args.gas}（σ_inel = {GAS_XSECT_NM2[args.gas]} nm^2）")
    print(f"数密度 n = {n:.3e} nm^-3  @ {args.pressure} mbar / {args.temperature:.2f} K")
    print(f"非弹性平均自由程 IMFP = {lam / 1e6:.3f} mm")
    print(f"样品-分析器 {args.distance_mm} mm 单程非弹性散射占比 = {frac * 100:.1f}%")
    print(f"无散射主信号剩余 ≈ {(1.0 - frac) * 100:.1f}%")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="autoxps", description="AutoXPS CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sim = sub.add_parser("simulate", help="生成仿真数据集")
    sim.add_argument("--n", type=int, default=50000)
    sim.add_argument("--seed", type=int, default=1)
    sim.add_argument("--refs", type=Path, default=DEFAULT_REFS)
    sim.add_argument("--out", type=Path, default=Path("data/datasets/co2p.h5"))
    sim.set_defaults(func=cmd_simulate)
    tr = sub.add_parser("train", help="训练 CNN")
    tr.add_argument("--data", type=Path, required=True)
    tr.add_argument("--epochs", type=int, default=100)
    tr.add_argument("--batch-size", type=int, default=128)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--out", type=Path, default=Path("data/models/co2p"))
    tr.set_defaults(func=cmd_train)
    nap = sub.add_parser("nap", help="近常压 XPS 气体散射评估（IMFP/散射占比）")
    nap.add_argument("--gas", default="N2", help="气体：He/H2/N2/O2")
    nap.add_argument("--pressure", type=float, default=1.0, help="压强 (mbar)")
    nap.add_argument("--distance-mm", type=float, default=0.5, help="样品-分析器距离 (mm)")
    nap.add_argument("--temperature", type=float, default=300.15, help="温度 (K)")
    nap.set_defaults(func=cmd_nap)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
