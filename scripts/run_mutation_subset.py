"""按文件子集运行变异引擎（quality/run_checks.py 的 stage_mutate 本就接受文件列表）。

选择依据：数据正确性核心不变量（模型/分数/数据集/导入分发）。
完整 603 变异体需 ~7h，子集 61 个 ≈ 45min。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "quality"))

import run_checks  # noqa: E402

SUBSET = [
    "src/autoxps/core/model.py",
    "src/autoxps/sim/combine.py",
    "src/autoxps/sim/dataset.py",
    "src/autoxps/ml/dataset.py",
    "src/autoxps/core/importers/__init__.py",
    "src/autoxps/core/importers/kfitting.py",
    "src/autoxps/core/importers/vamas.py",
]


def main() -> int:
    cfg = run_checks.load_config()
    files = [ROOT / p for p in SUBSET]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        print("缺少文件:", missing)
        return 2
    ok = run_checks.stage_mutate(cfg, files)
    print("MUTATION_SUBSET:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
