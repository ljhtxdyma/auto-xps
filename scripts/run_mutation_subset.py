"""按文件子集运行变异引擎（quality/run_checks.py 的 stage_mutate 本就接受文件列表）。

用法（从仓库根目录、用仓库 .venv 运行）：
    python scripts/run_mutation_subset.py                        # 默认子集，见 SUBSET
    python scripts/run_mutation_subset.py src/autoxps/core/x.py   # 只跑本次改动的模块

默认子集的选择依据：数据正确性核心不变量（模型/分数/数据集/导入分发）。
每个变异体都在隔离副本中跑一遍全量测试，耗时约为"变异体数 × 全量测试时间"：
本机 2026-12-02 实测全量测试约 175 秒；默认子集 158 个体约 8 小时，`src/`
全量 3216 个体（2026-12-03 源码）约 156 小时。数量随源码变化（脚本启动时打印实际数字），以上按当日源码实测。
引擎在第一个非断言失败处中止，所以请对本次改动的模块单独运行并保存输出；子集
结果不得表述为全量变异通过，也不替代完整工程门和科学验收。

中断后重跑同一条命令即可续跑：每个变异体的结论一得出就记入 build/mutation-subset.json，
重跑时只跑还没有结论的个体。结论只在源码、测试、数据和引擎与上次逐字节相同时沿用。
两个进程可以在同一棵源码树上同时跑不同的模块（例如一路默认子集、一路改动的模块），
它们共用这个文件，各自的结论不会互相覆盖。
引擎按墙钟时间给每个子进程 300 秒，电脑睡眠、合盖待机或机器被别的任务占满时，正在跑
的个体会超时；这种超时最多重跑 RETRIES 次。其余基础设施错误（泄漏的线程、快照外的
导入、子进程崩溃）与存活体一样只看一次就判失败。基线没有通过时失败行写出引擎给出的错误，
基线被测试的断言判死时写出失败的用例。Ctrl+C 可随时中断，已得出的结论保留。
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
import re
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
JOURNAL = ROOT / "build" / "mutation-subset.json"
RETRIES = 2  # 同一个体（或基线）连续超时后最多重跑的次数
BASELINE = "baseline"
STATUS_LINE = re.compile(r"  \[(killed|passed|infrastructure_error)\] (.+?): (.*)")


def select_files(paths: list[str]) -> list[Path]:
    """命令行给了路径就只用这些（相对仓库根），否则用默认子集。"""
    return [ROOT / p for p in (paths or SUBSET)]


def load_engine():
    """与 run_checks.stage_mutate 相同的方式加载引擎：判断标准只在引擎里。"""
    spec = importlib.util.spec_from_file_location(
        "autoxps_quality_mutation", ROOT / "quality" / "mutation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fingerprint(engine) -> str:
    """快照会复制的每个文件的内容摘要，忽略规则取自引擎（build/ 不在其中，日志自身不算）。"""
    mark = hashlib.sha256()
    for directory, folders, files in os.walk(ROOT, followlinks=False):
        ignored = engine._ignore(directory, folders + files)
        folders[:] = [name for name in folders if name not in ignored]
        for path in sorted(Path(directory) / name for name in files if name not in ignored):
            mark.update(path.relative_to(ROOT).as_posix().encode("utf-8") + b"\0")
            mark.update(digest(path.read_bytes()).encode("ascii"))
    return mark.hexdigest()


def read_journal():
    """结论文件里的 (源码树指纹, {（文件, 标签, 变异后源码摘要）: 状态})；没有、写坏或正被
    另一个进程替换时为 (None, {})。"""
    try:
        journal = json.loads(JOURNAL.read_text(encoding="utf-8"))
        return journal["fingerprint"], {tuple(row[:3]): row[3] for row in journal["decisions"]}
    except (OSError, ValueError, KeyError, TypeError):
        return None, {}


def load_journal(mark: str) -> dict:
    """上次运行留下的结论；源码树变了就不沿用。"""
    stored, decisions = read_journal()
    if stored is not None and stored != mark:
        print("源码、测试、数据或引擎自上次运行后有改动，之前的结论不再沿用。")
        return {}
    return decisions if stored == mark else {}


def save_journal(mark: str, decided: dict) -> None:
    """整体替换结论文件。两个进程可以在同一棵源码树上同时跑不同的模块，它们共用这个
    文件：写入前先并入文件里已有的结论（自己的新证据优先），对方的下一次写入也会
    把这一份带回去。"""
    stored, on_disk = read_journal()
    if stored == mark:
        for key, status in on_disk.items():
            decided.setdefault(key, status)
    JOURNAL.parent.mkdir(parents=True, exist_ok=True)
    temporary = JOURNAL.with_name(f"{JOURNAL.name}.{os.getpid()}.tmp")
    rows = sorted([*key, status] for key, status in decided.items())
    temporary.write_text(json.dumps({"fingerprint": mark, "decisions": rows}, ensure_ascii=False),
                         encoding="utf-8")
    temporary.replace(JOURNAL)


class _Tee:
    """引擎每得出一个结论就打印一行。原样转发，同时按顺序交给回调：
    中途被打断（Ctrl+C、关机）时，已经得出的结论已经落盘。"""

    def __init__(self, stream, note):
        self.stream, self.note, self.pending = stream, note, ""

    def write(self, text):
        self.stream.write(text)
        self.pending += text
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            match = STATUS_LINE.fullmatch(line.rstrip("\r"))
            if match:
                self.note(*match.groups())

    def flush(self):
        self.stream.flush()


def timed_out(outcome: dict) -> bool:
    return any(error.startswith("Timed out after") for error in outcome.get("errors", []))


def failure_detail(outcome: dict) -> list:
    """失败行里的证据：引擎给出的错误。基线被测试的断言判死时错误列表是空的（2026-12-08 一次
    基线失败只留下“基线: []”，事后查不出是哪条用例），这时是失败的用例。"""
    return list(outcome.get("errors", [])) or list(outcome.get("assertion_failures", []))


def pass_once(engine, cfg, files, pending, mark, decided) -> dict:
    """把还没有结论的个体交给引擎跑一轮（引擎自己先跑一遍基线）。"""
    texts = {relative: (ROOT / relative).read_text(encoding="utf-8") for _, relative, _, _ in pending}
    planned = {}
    for _, relative, label, code in pending:
        planned.setdefault(digest(texts[relative].encode("utf-8")), []).append((label, code))
    seen = 0

    def note(status, *_):
        nonlocal seen
        if status != "infrastructure_error":
            decided[pending[seen][0]] = status
            save_journal(mark, decided)
        seen += 1

    with contextlib.redirect_stdout(_Tee(sys.stdout, note)):
        return engine.run_isolated(ROOT, cfg, files,
                                   lambda text: planned.get(digest(text.encode("utf-8")), []))


def first_failure(report: dict, pending: list):
    """引擎这一轮哪里出了问题。没有问题返回 None；否则给出
    （用来计重跑次数的键, 出错的证据, 说明），键为 None 表示重跑也无济于事。"""
    errors = report.get("errors", [])
    rows = report.get("mutants", [])
    if not errors:
        return None if len(rows) == len(pending) else (None, {}, "引擎没有给出全部结论")
    if "baseline" not in report:
        return None, {"errors": errors}, "引擎没能开始"
    if report["baseline"].get("status") != "passed":
        return BASELINE, report["baseline"], "基线"
    if not rows or rows[-1]["status"] != "infrastructure_error":
        return None, {"errors": errors}, "引擎中止的原因不明"
    key, relative, label, _ = pending[len(rows) - 1]
    return key, rows[-1], f"{relative}: {label}"


def run(engine, cfg, files, mutants) -> int:
    mark = fingerprint(engine)
    decided = load_journal(mark)
    keys = [(relative, label, digest(code.encode("utf-8"))) for relative, label, code in mutants]
    reused = sum(key in decided for key in keys)
    if reused:
        print(f"其中 {reused} 个在同一棵源码树上已有结论，只跑剩下的 {len(mutants) - reused} 个。")
    retries: dict = {}
    failures: list[str] = []
    try:
        while pending := [(key, *mutant) for key, mutant in zip(keys, mutants) if key not in decided]:
            report = pass_once(engine, cfg, files, pending, mark, decided)
            for row, (key, *_) in zip(report.get("mutants", []), pending):
                if row["status"] != "infrastructure_error":
                    decided[key] = row["status"]
            save_journal(mark, decided)
            problem = first_failure(report, pending)
            if problem is None:
                continue
            target, outcome, description = problem
            retries[target] = retries.get(target, 0) + 1
            if not timed_out(outcome) or retries[target] > RETRIES:
                failures.append(f"{description}: {failure_detail(outcome)}")
                break
            print(f"  [重跑 {retries[target]}/{RETRIES}] {description} 超时（电脑睡眠或被占用），重跑这一个")
    except KeyboardInterrupt:
        print("\n[中断] 已得出的结论已保存，重新运行同一条命令即可续跑。")
        return 130
    killed = sum(decided.get(key) == "killed" for key in keys)
    survivors = [f"{relative}: {label}" for (relative, label, _), key in zip(mutants, keys)
                 if decided.get(key) == "passed"]
    origin = f"（其中 {reused} 个沿用之前的结论）" if reused else ""
    print(f"\nIsolated mutations: {len(mutants)}, assertion kills: {killed}{origin}")
    for failure in failures:
        print(f"  [FAIL] {failure}")
    for survivor in survivors:
        print(f"  [FAIL] 存活变异体: {survivor}")
    ok = not failures and not survivors
    if not ok:
        print("[FAIL] Mutation stage: baseline, survivor, or infrastructure failure")
    print("MUTATION_SUBSET:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(line_buffering=True)  # 输出重定向到文件时也逐行可见
    cfg = run_checks.load_config()
    files = select_files(list(sys.argv[1:] if argv is None else argv))
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        print("缺少文件:", missing)
        return 2
    mutants = []
    for file in files:
        relative = file.relative_to(ROOT).as_posix()
        mutants += [(relative, label, code)
                    for label, code in run_checks.make_mutants(file.read_text(encoding="utf-8"))]
    print(f"变异目标 {len(files)} 个文件、{len(mutants)} 个变异体；每个都在隔离副本中跑全量测试。")
    return run(load_engine(), cfg, files, mutants)


if __name__ == "__main__":
    raise SystemExit(main())
