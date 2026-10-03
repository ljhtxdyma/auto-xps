"""探索比较：用户 CoOx 实测工程的 CNN/精修结果与人工拟合模型。

退出 0 只表示处理完成，不代表科学验收；默认报告写入 build/exploratory。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import autoxps._prelude  # noqa: F401, E402
from autoxps.core.importers.kfitting import read_kfitting  # noqa: E402
from autoxps.fit.refine import refine  # noqa: E402
from autoxps.ml.predict import PhasePredictor  # noqa: E402

COOX = ROOT.parent / "KherveFitting_1.921" / "Backup" / "CoOx_26g03_085309.json"
MODEL = ROOT / "data" / "models" / "co2p"
REFS = ROOT / "data" / "references"
NOTE = ROOT / "build" / "exploratory" / "validate_co2p.md"


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=COOX)
    parser.add_argument("--output", type=Path, default=NOTE)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--refs", type=Path, default=REFS)
    return parser.parse_args(argv)


def compare_region(region, predictor, lines, errors):
    """保留 CNN 证据；精修异常或空结果必须使本次处理失败。"""
    try:
        cnn = predictor.predict(region)
    except Exception as exc:
        errors.append(f"predict | {region.name} | {type(exc).__name__}: {exc}")
        return
    refined = None
    try:
        refined = refine(region, predictor.library, init_fractions=cnn["fractions"])
        if refined is None:
            raise ValueError("精修返回 None")
    except Exception as exc:
        errors.append(f"refine | {region.name} | {type(exc).__name__}: {exc}")
    lines += ["", "## AutoXPS 结果", "",
              "| 相 | CNN 分数 | ± std | lmfit 精修 |", "|---|---|---|---|"]
    refined_fractions = dict(zip(refined.phases, refined.fractions)) if refined else {}
    for phase, value, std in zip(cnn["phases"], cnn["fractions"], cnn["std"], strict=True):
        fitted = f"{refined_fractions[phase]:.2f}" if phase in refined_fractions else "—"
        lines.append(f"| {phase} | {value:.2f} | ±{std:.2f} | {fitted} |")
    if refined is not None:
        lines += ["", f"- 精修漂移 {refined.shift_eV:+.2f} eV，附加展宽 FWHM "
                  f"{refined.fwhm_eV:.2f} eV，R² = {refined.r_squared:.3f}"]
    co3o4 = dict(zip(cnn["phases"], cnn["fractions"])).get("Co3O4")
    if co3o4 is not None:
        lines += ["", f"- CNN 的 Co3O4 系数为 {co3o4:.0%}；人工单相模型仅作探索对照。"]


def finish(lines, errors, output, discovered, paired, executed):
    lines += ["", "## 处理记录", "",
              f"- 发现区域：{discovered}；配对主案例：{paired}；执行：{executed}；"
              f"失败主案例：{int(bool(errors))}；排除区域：{max(0, discovered-paired)}。",
              "- 主比较仅使用首个 Co2p 区域；其余区域不属于本次预定主案例。",
              "- 原参考强度混合系数与人工拟合组分面积占比未证实可定量等价。",
              "- 退出 0 仅表示处理完成，不代表科学验收通过。"]
    if errors:
        lines += ["", "### 错误（阶段 | 区域 | 原因）", *[f"- {e}" for e in errors]]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"探索报告 → {output}；错误 {len(errors)}")
    return int(bool(errors))


def main(argv=None) -> int:
    args = options(argv)
    lines = ["# Co 2p 探索比较（用户实测 CoOx）", "",
             f"- 数据：{args.input}", f"- 模型：{args.model}；参考谱：{args.refs}"]
    errors = []
    discovered = paired = executed = 0
    stage = "import"
    try:
        regions = read_kfitting(args.input)
        discovered = len(regions)
        region = next((r for r in regions if r.name.startswith("Co2p")), None)
        if region is None:
            raise ValueError("缺少预期 Co2p 主区域")
        paired = 1
        stage = "manual-model"
        levels = json.loads(args.input.read_text(encoding="utf-8"))["Core levels"]
        peaks = levels[region.name]["Fitting"]["Peaks"]
        if not peaks:
            raise ValueError("人工拟合 Peaks 为空")
        lines.append(f"- 区域：{region.name}（{region.n_points} 点）；人工模型：{' + '.join(peaks)}")
        stage = "model-load"
        predictor = PhasePredictor.load(args.model, args.refs)
        executed = 1
        stage = "compare"
        compare_region(region, predictor, lines, errors)
    except Exception as exc:
        errors.append(f"{stage} | {args.input} | {type(exc).__name__}: {exc}")
    return finish(lines, errors, args.output, discovered, paired, executed)


if __name__ == "__main__":
    raise SystemExit(main())
