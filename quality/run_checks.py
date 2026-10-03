#!/usr/bin/env python3
"""确定性质量门流水线（agent 驱动开发用）。

快速阶段（几秒）：
  1. 单元测试 + 行覆盖率         pytest + coverage
  2. 每函数圈复杂度              radon
  3. 每函数 CRAP 分数            cc^2 * (1 - cov)^3 + cc

可选阶段：
  --mutate   变异测试（mutmut），慢但无情，等价于文章里的“强化器”

退出码 0 = 全部门禁绿灯。
Agent 规则：本脚本退出码非 0 时不得声称任务完成；
            未经人类批准不得放宽 config.toml 中的阈值。
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(__file__).resolve().parent / "config.toml"
COV_JSON = Path(__file__).resolve().parent / ".coverage.json"
LINE = "=" * 72

try:  # Windows 控制台默认 GBK，强制 UTF-8 防止输出乱码
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def load_config() -> dict:
    with open(CONFIG_PATH, "rb") as f:
        return tomllib.load(f)


def collect_src_files(cfg: dict) -> list[Path]:
    exclude = set(cfg["paths"].get("exclude_parts", []))
    files: list[Path] = []
    for d in cfg["paths"]["src_dirs"]:
        for p in sorted((ROOT / d).rglob("*.py")):
            parts = p.relative_to(ROOT).parts
            if any(seg in exclude for seg in parts):
                continue
            if p.name.startswith("test_") or p.name.endswith("_test.py"):
                continue
            files.append(p)
    return files


def _python_env() -> dict[str, str]:
    """统一父子 Python 进程的默认文本编码，保留其他环境设置。"""
    return dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")


def stage_tests(cfg: dict) -> tuple[bool, dict | None]:
    """阶段 1：pytest 全量回归 + 覆盖率 JSON。测试挂了就不再跑后续阶段。"""
    cmd = [sys.executable, "-m", "pytest", "-q", *cfg["paths"]["test_dirs"]]
    for s in cfg["paths"]["src_dirs"]:
        cmd += ["--cov", s]
    cmd += ["--cov-report=term-missing", f"--cov-report=json:{COV_JSON}"]
    proc = subprocess.run(cmd, cwd=ROOT, env=_python_env())
    if proc.returncode == 5:
        print("\n[FAIL] 没有收集到任何测试 —— 空测试套件不算通过。")
        return False, None
    if proc.returncode != 0:
        print("\n[FAIL] 单元测试未通过，先修测试再谈其他门禁。")
        return False, None
    data = json.loads(COV_JSON.read_text(encoding="utf-8"))
    return True, data


def _iter_functions(node: ast.AST, prefix: str = ""):
    """按源码作用域枚举每个函数一次，包括闭包、局部类方法及异步函数。"""
    for child in ast.iter_child_nodes(node):
        scope = prefix
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = f"{prefix}.{child.name}" if prefix else child.name
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield scope, child
        yield from _iter_functions(child, scope)


def stage_complexity_crap(cfg: dict, files: list[Path], cov_data: dict) -> list[dict]:
    """阶段 2+3：radon 圈复杂度 × 函数级覆盖率 = CRAP 分数。

    函数覆盖率是行级近似：函数体内的语句行中，已执行行占比。
    """
    from radon.complexity import cc_visit_ast

    cov_by_file = {}
    for k, v in cov_data["files"].items():
        cov_by_file[(ROOT / k).resolve()] = v

    rows: list[dict] = []
    for f in files:
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        entry = cov_by_file.get(f.resolve())
        executed = set(entry["executed_lines"]) if entry else set()
        missing = set(entry["missing_lines"]) if entry else set()
        rel = f.relative_to(ROOT).as_posix()
        for name, fn in _iter_functions(tree):
            span = set(range(fn.lineno, fn.end_lineno + 1))
            stmts = span & (executed | missing)
            cov = len(span & executed) / len(stmts) if stmts else 0.0
            cc = cc_visit_ast(fn)[0].complexity
            rows.append({
                "file": rel, "func": name, "line": fn.lineno, "cc": cc,
                "cov": cov, "crap": cc * cc * (1.0 - cov) ** 3 + cc,
                "coverage_missing": not stmts,
            })
    return rows


def print_table(rows: list[dict]) -> None:
    print(f"\n{'文件':<32}{'函数':<22}{'CC':>4}{'覆盖率':>8}{'CRAP':>8}")
    print("-" * 76)
    for r in rows:
        print(f"{r['file']:<32}{r['func']:<22}{r['cc']:>4}{r['cov']*100:>7.0f}%{r['crap']:>8.1f}")


def make_mutants(source: str) -> list[tuple[str, str]]:
    """生成变异体：返回 (描述, 变异后源码) 列表。

    操作符集合是经典最小集：比较符互换、算术符互换、and/or 互换、数字常量 +1。
    mutmut 3.x 不支持原生 Windows，这里用内置 AST 引擎实现同样的事。
    """
    import ast
    import copy

    compare_swap = {
        ast.Lt: (">", ast.Gt), ast.Gt: ("<", ast.Lt),
        ast.LtE: (">=", ast.GtE), ast.GtE: ("<=", ast.LtE),
        ast.Eq: ("!=", ast.NotEq), ast.NotEq: ("==", ast.Eq),
        ast.Is: ("is not", ast.IsNot), ast.IsNot: ("is", ast.Is),
        ast.In: ("not in", ast.NotIn), ast.NotIn: ("in", ast.In),
    }
    binop_swap = {
        ast.Add: ("-", ast.Sub), ast.Sub: ("+", ast.Add),
        ast.Mult: ("/", ast.Div), ast.Div: ("*", ast.Mult),
    }
    sym = {ast.Lt: "<", ast.Gt: ">", ast.LtE: "<=", ast.GtE: ">=",
           ast.Eq: "==", ast.NotEq: "!=", ast.Is: "is", ast.IsNot: "is not",
           ast.In: "in", ast.NotIn: "not in",
           ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}

    tree = ast.parse(source)
    mutants: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        spots: list[tuple[str, object]] = []
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            op = type(node.ops[0])
            if op in compare_swap:
                spots.append(("compare", compare_swap[op][1]))
        elif isinstance(node, (ast.BinOp, ast.AugAssign)):
            op = type(node.op)
            if op in binop_swap:
                spots.append(("binop", binop_swap[op][1]))
        elif isinstance(node, ast.BoolOp):
            spots.append(("boolop", ast.Or if isinstance(node.op, ast.And) else ast.And))
        elif (isinstance(node, ast.Constant)
              and isinstance(node.value, (int, float))
              and not isinstance(node.value, bool)):
            spots.append(("const", node.value + 1))

        for kind, new in spots:
            if kind == "compare":
                old_sym, new_sym = sym[type(node.ops[0])], sym[new]
                desc = f"第 {node.lineno} 行：{old_sym} -> {new_sym}"
            elif kind == "binop":
                old_sym, new_sym = sym[type(node.op)], sym[new]
                desc = f"第 {node.lineno} 行：{old_sym} -> {new_sym}"
            elif kind == "boolop":
                old_sym = "and" if isinstance(node.op, ast.And) else "or"
                desc = f"第 {node.lineno} 行：{old_sym} -> {'or' if old_sym == 'and' else 'and'}"
            else:
                desc = f"第 {node.lineno} 行：常量 {node.value} -> {new}"

            t = copy.deepcopy(tree)
            for n2 in ast.walk(t):
                if (getattr(n2, "lineno", None), getattr(n2, "col_offset", None),
                        type(n2).__name__) == (
                        node.lineno, node.col_offset, type(node).__name__):
                    if kind == "compare":
                        n2.ops[0] = new()
                    elif kind == "binop":
                        n2.op = new()
                    elif kind == "boolop":
                        n2.op = new()
                    else:
                        n2.value = new
                    break
            mutants.append((desc, ast.unparse(t)))
    return mutants


def stage_mutate(cfg: dict, files: list[Path]) -> bool:
    """Run a verified baseline and assertion-only mutations in disposable copies."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "autoxps_quality_mutation", Path(__file__).with_name("mutation.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = module.run_isolated(ROOT, cfg, files, make_mutants)
    outcomes = report["mutants"]
    killed = sum(row["status"] == "killed" for row in outcomes)
    print(f"\nIsolated mutations: {len(outcomes)}, assertion kills: {killed}")
    for error in report["errors"]:
        print(f"  [FAIL] {error}")
    if not report["passed"]:
        print("[FAIL] Mutation stage: baseline, survivor, or infrastructure failure")
    return report["passed"]


def main() -> int:
    ap = argparse.ArgumentParser(description="确定性质量门")
    ap.add_argument("--mutate", action="store_true", help="追加变异测试阶段（慢）")
    ap.add_argument("--top", type=int, default=15, help="CRAP 报告显示前 N 名")
    args = ap.parse_args()

    cfg = load_config()
    th = cfg["thresholds"]
    failures: list[str] = []

    print(LINE)
    print("阶段 1/3  单元测试 + 覆盖率（pytest + coverage）")
    print(LINE)
    ok, cov_data = stage_tests(cfg)
    if not ok:
        return 1
    overall = cov_data.get("totals", {}).get("percent_covered", 0.0)
    need = th["min_coverage"] * 100
    if overall + 1e-9 < need:
        failures.append(f"总覆盖率 {overall:.1f}% < 下限 {need:.0f}%")
        print(f"[FAIL] {failures[-1]}")
    else:
        print(f"[PASS] 总体行覆盖率 {overall:.1f}% >= {need:.0f}%")

    print("\n" + LINE)
    print("阶段 2/3 + 3/3  圈复杂度（radon）+ CRAP 分数 = cc^2*(1-cov)^3+cc")
    print(LINE)
    files = collect_src_files(cfg)
    if not files:
        print("[FAIL] config.toml 的 src_dirs 下没有找到任何 Python 文件。")
        return 1
    rows = sorted(stage_complexity_crap(cfg, files, cov_data), key=lambda r: -r["crap"])
    print_table(rows[: args.top] if len(rows) > args.top else rows)
    if len(rows) > args.top:
        print(f"（仅显示 CRAP 最高的前 {args.top} 项，共 {len(rows)} 个函数）")

    missing_cov = [r for r in rows if r["coverage_missing"]]
    if missing_cov:
        msg = "函数缺少覆盖率记录：" + ", ".join(
            f"{r['file']}:{r['line']} {r['func']}" for r in missing_cov
        )
        failures.append(msg)
        print(f"[FAIL] {msg}")

    cc_bad = [r for r in rows if r["cc"] > th["max_cc"]]
    crap_bad = [r for r in rows if r["crap"] > th["max_crap"]]
    if cc_bad:
        msg = f"{len(cc_bad)} 个函数圈复杂度 > {th['max_cc']}：拆分它们"
        failures.append(msg)
        print(f"[FAIL] {msg}")
    else:
        print(f"[PASS] 所有函数圈复杂度 <= {th['max_cc']}")
    if crap_bad:
        msg = (f"{len(crap_bad)} 个函数 CRAP > {th['max_crap']}："
               f"要么补测试提高覆盖率，要么降低复杂度")
        failures.append(msg)
        print(f"[FAIL] {msg}")
    else:
        print(f"[PASS] 所有函数 CRAP <= {th['max_crap']}")

    if args.mutate:
        print("\n" + LINE)
        print("阶段 4  变异测试 —— 强化器（内置 AST 引擎，原生 Windows 可用）")
        print(LINE)
        if not stage_mutate(cfg, files):
            failures.append("变异测试存在存活变异体")

    print("\n" + LINE)
    if failures:
        print("结果：FAIL —— 以下门禁未通过：")
        for m in failures:
            print(f"  * {m}")
        print("规则：修复代码；不许放宽阈值、不许删检查、不许改测试迎合实现。")
        print(LINE)
        return 1
    print("结果：PASS —— 所有关卡绿灯，可以汇报“完成”。")
    print(LINE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
