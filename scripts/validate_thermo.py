"""探索比较：Thermo VGD 与 Cu(111) VAMAS 的 Cu2p CNN/精修结果。

正式导入器负责能量轴转换；退出 0 仅表示处理完成，不代表科学验收。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import autoxps._prelude  # noqa: F401, E402
from autoxps.core.importers import sniff_and_import  # noqa: E402
from autoxps.core.importers.vamas import read_vamas  # noqa: E402
from autoxps.core.importers.vgd import _position_prefix  # noqa: E402
from autoxps.core.model import XPSRegion  # noqa: E402
from autoxps.fit.refine import refine  # noqa: E402
from autoxps.ml.predict import PhasePredictor  # noqa: E402

EXPERIMENT = ROOT.parent / "Experiment"
MODEL = ROOT / "data" / "models" / "cu2p"
REFS = ROOT / "data" / "references-cu2p"
NOTE = ROOT / "build" / "exploratory" / "validate_thermo.md"
CU111 = ROOT.parent / "xpsdeeplearning/src/xpsdeeplearning/data/measured/Cu(111) oxidation.vms"


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=EXPERIMENT)
    parser.add_argument("--cu111", type=Path, default=CU111)
    parser.add_argument("--output", type=Path, default=NOTE)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--refs", type=Path, default=REFS)
    return parser.parse_args(argv)


def record_error(errors, source, stage, exc):
    errors.append({"source": str(source), "stage": stage,
                   "error": f"{type(exc).__name__}: {exc}"})


def position_regions(path, errors):
    """逐文件导入，避免批量入口跳过坏 VGD 后留下成功报告。"""
    files = [path]
    if path.is_dir():
        files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() == ".vgd")
    regions = []
    if not files:
        record_error(errors, path, "import", ValueError("输入目录不含 VGD 文件"))
    for source in files:
        try:
            imported = sniff_and_import(source)
            prefix = _position_prefix(source) if path.is_dir() else None
            for region in imported:
                if prefix:
                    region.name = f"{prefix}·{region.name}"
                regions.append(region)
        except Exception as exc:
            record_error(errors, source, "import", exc)
    return regions, len(files)


def oxidation_regions(path, errors):
    """read_vamas 已返回结合能；仅复制名称、数组及元数据。"""
    try:
        blocks = read_vamas(path)
    except Exception as exc:
        record_error(errors, path, "vamas-import", exc)
        return [], []
    selected, excluded = [], []
    for index, region in enumerate(blocks, 1):
        if "u2p" not in region.name.lower() or region.n_points <= 900:
            excluded.append(f"{path} 块 {index} ({region.name})：不是 >900 点的 Cu2p 预定窗口")
            continue
        selected.append(XPSRegion(name=f"Cu111-ox{len(selected)+1}",
                                  be=region.be.copy(), counts=region.counts.copy(),
                                  meta=dict(region.meta)))
    return selected, excluded


def analyze(predictor: PhasePredictor, region: XPSRegion) -> dict:
    cnn = dict(predictor.predict(region))
    try:
        cnn["refined"] = refine(region, predictor.library, init_fractions=cnn["fractions"])
        if cnn["refined"] is None:
            raise ValueError("精修返回 None")
    except Exception as exc:
        cnn["refine_error"] = f"{type(exc).__name__}: {exc}"
    return cnn


def append_case(predictor, region, source, lines, errors):
    """记录本案例结果或错误；CNN 失败也不影响后续区域。"""
    try:
        result = analyze(predictor, region)
        refined = result.get("refined")
        if "refine_error" in result:
            errors.append({"source": str(source), "stage": f"refine:{region.name}",
                           "error": result["refine_error"]})
        phases = refined.phases if refined is not None else result["phases"]
        fractions = refined.fractions if refined is not None else result["fractions"]
        values = ", ".join(f"{p}: {float(f):.2f}" for p, f in zip(phases, fractions, strict=True))
        metrics = (f"{refined.shift_eV:+.2f} | {refined.fwhm_eV:.2f} | {refined.r_squared:.3f}"
                   if refined is not None else "— | — | —")
        lines.append(f"| {region.name} | {values} | {'精修' if refined is not None else 'CNN（精修失败）'}"
                     f" | {metrics} |")
    except Exception as exc:
        record_error(errors, source, f"analyze:{region.name}", exc)
        lines.append(f"| {region.name} | 处理失败，见错误记录 | — | — | — | — |")


def finish(lines, errors, excluded, output, files, discovered, paired, executed):
    failed = len({(e["source"], e["stage"]) for e in errors})
    lines += ["", "## 处理记录", "",
              f"- 发现主输入文件：{files}；发现区域/谱块：{discovered}；"
              f"配对预定区域：{paired}；执行区域：{executed}；失败阶段：{failed}；"
              f"排除区域：{len(excluded)}。",
              "- 退出 0 仅表示处理完成，不代表科学验收通过。",
              "- CNN/精修系数基于原参考强度；本探索未新增定量验收阈值。"]
    if excluded:
        lines += ["", "### 排除记录", *[f"- {item}" for item in excluded]]
    if errors:
        lines += ["", "### 错误（文件 | 阶段 | 原因）",
                  *[f"- {e['source']} | {e['stage']} | {e['error']}" for e in errors]]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"探索报告 → {output}；错误 {len(errors)}")
    return int(bool(errors))


def main(argv=None) -> int:
    args = options(argv)
    errors, excluded = [], []
    regions, files = position_regions(args.input, errors)
    cu2p = sorted((r for r in regions if r.name.split("·")[-1] == "Cu2p"), key=lambda r: r.name)
    excluded += [f"{r.name}：主输入非 Cu2p 区域" for r in regions if r.name.split("·")[-1] != "Cu2p"]
    blocks, other_blocks = oxidation_regions(args.cu111, errors)
    excluded += other_blocks
    for source, selected in ((args.input, cu2p), (args.cu111, blocks)):
        if not selected:
            record_error(errors, source, "selection", ValueError("缺少预期 Cu2p 主案例"))
    predictor = None
    if cu2p or blocks:
        try:
            predictor = PhasePredictor.load(args.model, args.refs)
        except Exception as exc:
            record_error(errors, args.model, "model-load", exc)
    lines = ["# Thermo / Cu(111) Cu2p 探索比较", "",
             f"- 主输入：{args.input}；外部序列：{args.cu111}",
             f"- 模型：{args.model}；参考谱：{args.refs}",
             "- VAMAS 的 KE/BE 由正式导入器按块元数据转换一次；此处直接使用返回的 BE/counts。"]
    executed = 0
    for title, source, selected in (("各位置 Cu2p", args.input, cu2p),
                                     ("Cu(111) 逐级氧化序列", args.cu111, blocks)):
        lines += ["", f"## {title}", "",
                  "| 区域 | 相系数 | 来源 | 漂移 (eV) | 附加展宽 FWHM (eV) | R² |",
                  "|---|---|---|---|---|---|"]
        if predictor is None:
            lines.append("模型不可用，所选区域未执行。")
            continue
        for region in selected:
            executed += 1
            append_case(predictor, region, region.meta.get("source", source), lines, errors)
    return finish(lines, errors, excluded, args.output, files,
                  len(regions)+len(blocks)+len(other_blocks), len(cu2p)+len(blocks), executed)


if __name__ == "__main__":
    raise SystemExit(main())
