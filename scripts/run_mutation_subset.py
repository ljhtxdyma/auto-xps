"""按文件子集运行变异引擎（quality/run_checks.py 的 stage_mutate 本就接受文件列表）。

用法（从仓库根目录、用仓库 .venv 运行）：
    python scripts/run_mutation_subset.py                        # 默认子集，见 SUBSET
    python scripts/run_mutation_subset.py src/autoxps/core/x.py   # 只跑本次改动的模块

默认子集的选择依据：数据正确性核心不变量（模型/分数/数据集/导入分发）。
每个变异体都在隔离副本中跑一遍全量测试，耗时约为"变异体数 × 全量测试时间"：
本机 2026-12-02 实测全量测试约 175 秒；默认子集 159 个体约 8 小时，`src/`
全量 3217 个体（2026-12-03 源码）约 156 小时。数量随源码变化（脚本启动时打印实际数字），以上按当日源码实测。引擎在
第一个非断言失败处中止，所以请对本次改动的模块单独运行并保存输出；子集
结果不得表述为全量变异通过，也不替代完整工程门和科学验收。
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


def select_files(paths: list[str]) -> list[Path]:
    """命令行给了路径就只用这些（相对仓库根），否则用默认子集。"""
    return [ROOT / p for p in (paths or SUBSET)]


def main(argv: list[str] | None = None) -> int:
    cfg = run_checks.load_config()
    files = select_files(list(sys.argv[1:] if argv is None else argv))
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        print("缺少文件:", missing)
        return 2
    count = sum(len(run_checks.make_mutants(f.read_text(encoding="utf-8"))) for f in files)
    print(f"变异目标 {len(files)} 个文件、{count} 个变异体；每个都在隔离副本中跑全量测试。")
    ok = run_checks.stage_mutate(cfg, files)
    print("MUTATION_SUBSET:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
