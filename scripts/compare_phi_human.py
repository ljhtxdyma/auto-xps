"""PHI 数据库探索比较：AutoXPS（纯原始 spe）vs 人工解析（.fit 拟合）。

数据：E:\\KherveFitting\\XPS（48 目录、319 个人工拟合、配对原始 spe）。
维度：
1. 峰位——人工 band 位置 vs 我们 find_peaks 最近峰（同目录原始谱）；
2. 化学态——人工 ChemState 名 vs 教材金律引擎 top 归属（含 C1s 荷电校准）；
3. 相定量——Co2p/Cu2p/Fe2p 用 CNN vs 人工双峰合并面积占比。

用法：.venv/Scripts/python scripts/compare_phi_human.py
默认产出：build/exploratory/compare_phi_human.md；处理完成不代表科学验收。
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autoxps.core.importers.phi import read_spe  # noqa: E402
from autoxps.identify.engine import (  # noqa: E402
    find_peaks,
    identify_all,
)
from autoxps.knowledge.textbook import TextbookKB  # noqa: E402
from autoxps.ml.families import family_of  # noqa: E402
from autoxps.ml.predict import PhasePredictor  # noqa: E402
from autoxps.paths import data_path  # noqa: E402

NOTE = ROOT / "build" / "exploratory" / "compare_phi_human.md"
REFERENCE_DIRS = {"co2p": "references", "cu2p": "references-cu2p", "fe2p": "references-fe2p"}


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT.parent / "XPS")
    parser.add_argument("--output", type=Path, default=NOTE)
    parser.add_argument("--model", type=Path, default=data_path("models"),
                        help="模型族根目录，内含 co2p/cu2p/fe2p 子目录")
    parser.add_argument("--refs", type=Path, default=data_path(),
                        help="参考谱根目录，内含 references/references-cu2p/references-fe2p")
    return parser.parse_args(argv)


def record_error(errors, source, stage, exc):
    errors.append({"source": str(source), "stage": stage,
                   "error": f"{type(exc).__name__}: {exc}"})


def predict_calibrated(predictor, region, shift):
    """与峰检测同号的校准副本；不修改原始测量数组。"""
    shifted = type(region)(name=region.name, be=region.be + shift,
                           counts=region.counts.copy(), meta=dict(region.meta))
    return predictor.predict(shifted)


def ratio_text(hit, total):
    return f"{hit}/{total}（{hit / total * 100:.0f}%）" if total else "不适用（0 个可比较条目）"


def finish(lines, errors, excluded, output, found, paired, executed):
    lines += ["", "## 处理记录", "",
              f"- 发现人工拟合：{found}；配对：{paired}；执行主比较：{executed}；"
              f"失败阶段：{len(errors)}；排除项：{len(excluded)}。",
              "- 退出 0 仅表示处理完成，不代表科学验收通过。",
              "- CNN 使用原参考强度混合系数，人工拟合使用组分面积占比；两者未证实可定量等价。"]
    if excluded:
        lines += ["", "### 排除/不适用记录", *[f"- {item}" for item in excluded]]
    if errors:
        lines += ["", "### 错误（文件 | 阶段 | 原因）",
                  *[f"- {e['source']} | {e['stage']} | {e['error']}" for e in errors]]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"探索报告 → {output}；错误 {len(errors)}")
    return int(bool(errors))


def parse_fit(path: Path):
    """人工拟合 → (区域名, [(峰位, 面积, 化学态), …])；空名伴随带并入主态。"""
    m = loadmat(path, squeeze_me=True, struct_as_record=False)
    region = str(m["RegionName"])
    bi = np.atleast_2d(m["BandInfo"])
    raw_names = np.atleast_1d(m.get("ChemStateNames", np.array([]))).tolist()
    names: list[str] = []
    for n in raw_names:
        s = str(n).strip()
        if not s or s == "[]":
            s = names[-1] if names else "Band"
        names.append(s)
    return region, [
        (float(bi[9][i]), float(bi[15][i]), names[i]) for i in range(len(bi[9]))
    ]


def human_state_fractions(bands):
    """双峰合并后的各化学态面积占比。"""
    tot: dict[str, float] = defaultdict(float)
    for _pos, area, state in bands:
        tot[state] += area
    s = sum(tot.values())
    return {k: v / s for k, v in tot.items()} if s > 0 else {}


def parse_ac_table(txt_path: Path):
    """MultiPak txt 的 Atomic Concentration Table → ({元素: RSF}, {元素: cycle1 原子%})。"""
    lines = txt_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for i, line in enumerate(lines):
        if "Atomic Concentration Table" in line:
            break
    else:
        return {}, {}
    header = lines[i + 2].split("	")
    rsf_row = lines[i + 3].split("	")
    data_row = lines[i + 5].split("	")
    elements = [c.strip() for c in header[3:] if c.strip()]
    rsf = {}
    for j, el in enumerate(elements):
        try:
            rsf[el] = float(rsf_row[3 + j])
        except (ValueError, IndexError) as exc:
            raise ValueError(f"{el} 的 RSF 缺失或无效") from exc
    at = {}
    for j, el in enumerate(elements):
        try:
            at[el] = float(data_row[3 + j])
        except (ValueError, IndexError) as exc:
            raise ValueError(f"{el} 的原子浓度缺失或无效") from exc
    return rsf, at


def net_area(region) -> float:
    """线性背景扣除后的净峰面积（c/s·eV）。"""
    be, cnt = region.be, region.counts
    bg = cnt[0] + (cnt[-1] - cnt[0]) * (be - be[0]) / (be[-1] - be[0])
    return float(abs(np.trapezoid(cnt - bg, be)))


def element_of_region(name: str) -> str:
    """区域名（如 Ta4f / C1s / Sb3d5）→ 元素符号（教材式，首字母大写）。"""
    m = re.match(r"([A-Za-z]+)", name)
    if not m:
        return ""
    s = m.group(1)
    return s[:1].upper() + s[1:].lower()


def atomic_ratio(txt, spe_map):
    """保留既有同套 RSF 面积比算法；无可比表返回 None。"""
    rsf, at = parse_ac_table(txt)
    if not rsf or not at:
        return None
    if any(not np.isfinite(value) or value <= 0 for value in rsf.values()):
        raise ValueError("RSF 必须为有限正数")
    if any(not np.isfinite(value) or value < 0 for value in at.values()):
        raise ValueError("原子浓度必须为有限非负数")
    ours_el = {}
    for name, reg in spe_map.items():
        key = name if name in rsf else next(
            (k for k in rsf if element_of_region(k) == element_of_region(name)), None)
        if key and key in at and net_area(reg) > 0:
            ours_el[key] = net_area(reg) / rsf[key]
    if len(ours_el) < 2:
        return None
    a, b = sorted(ours_el)[:2]
    if at[b] <= 0:
        raise ValueError(f"人工浓度比的分母 {b} 为零")
    hr, ours = at[a] / at[b], ours_el[a] / ours_el[b]
    return (txt.parent.name, txt.name, f"{a}/{b}", hr, ours, ours/hr) if hr > 0 else None


def spe_regions_by_name(folder: Path, errors, excluded) -> dict[str, object]:
    out: dict[str, object] = {}
    for s in sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() == ".spe"):
        try:
            reg = read_spe(s)
        except Exception as exc:
            record_error(errors, s, "spe-import", exc)
            continue
        if reg.name in out:
            excluded.append(f"{s}：重复区域 {reg.name}，沿用文件序首个表面谱")
        out.setdefault(reg.name, reg)  # 文件序首个 = 表面
    return out


def main(argv=None) -> int:
    args = options(argv)
    xps_root = args.input
    errors, excluded = [], []
    if not xps_root.is_dir():
        record_error(errors, xps_root, "input", ValueError("输入目录不存在或不是目录"))
    dirs = defaultdict(lambda: {"fit": [], "spe": {}})
    for f in xps_root.rglob("*"):
        if not f.is_file():
            continue
        if f.suffix.lower() == ".fit":
            dirs[f.parent]["fit"].append(f)
        elif f.suffix.lower() == ".spe":
            dirs[f.parent]["spe"].setdefault(f, None)

    rows = []  # (目录, 区域, 人工态, 人工峰位, 我们峰位, Δ峰位, 我们归属, verdict)
    quant_rows = []  # CNN 族定量对比
    ratio_rows = []  # 元素浓度比 A/B 对比（人工 AC 表 vs 我们 spe 面积法）
    state_hit = state_total = 0
    knowledge_hit = knowledge_total = 0
    knowledge_pos_ok = 0
    knowledge_miss: list[str] = []
    miss_states: list[str] = []
    pos_diffs: list[float] = []
    main_pos_diffs: list[float] = []

    predictors: dict[str, PhasePredictor] = {}
    found = sum(len(exts["fit"]) for exts in dirs.values())
    paired = executed = applicable_quant = 0
    KB = None
    if found:
        try:
            KB = TextbookKB.load()
        except Exception as exc:
            record_error(errors, "textbook", "knowledge-load", exc)

    for folder, exts in sorted(dirs.items()):
        fits = sorted(exts["fit"])
        if not fits:
            excluded.extend(f"{s}：目录无人工 .fit 对照" for s in exts["spe"])
            continue
        if not exts["spe"]:
            for fit in fits:
                record_error(errors, fit, "pair", ValueError("目录缺少原始 SPE"))
                excluded.append(f"{fit}：没有可配对原始 SPE")
            continue
        spe_map = spe_regions_by_name(folder, errors, excluded)
        if not spe_map:
            for fit in fits:
                record_error(errors, fit, "pair", ValueError("没有成功导入的 SPE"))
            continue
        regions = list(spe_map.values())
        try:
            reports = {r.region: r for r in identify_all(regions, KB)} if KB else {}
        except Exception as exc:
            record_error(errors, folder, "identify", exc)
            reports = {}

        # 元素浓度比对比：人工 AC 表（cycle1）vs 我们窄区净面积/同套 RSF
        for txt in sorted(folder.glob("*.txt")):
            try:
                ratio = atomic_ratio(txt, spe_map)
            except Exception as exc:
                record_error(errors, txt, "ac-table", exc)
                continue
            if ratio is None:
                excluded.append(f"{txt}：没有可配对的非零原子浓度比")
            else:
                ratio_rows.append(ratio)

        for fit in fits:
            try:
                region_name, bands = parse_fit(fit)
                if not bands:
                    raise ValueError("人工拟合不含峰带")
            except Exception as exc:
                record_error(errors, fit, "fit-parse", exc)
                continue
            main_band = max(bands, key=lambda b: b[1]) if bands else None
            # 知识层对比：人工主带位置 vs 教材态表最近态（不依赖 spe 校准/配对）
            el = KB.find_by_region(region_name) if KB else None
            if main_band and el is not None:
                states = el.tables.get(region_name) or next(iter(el.tables.values()), [])
                if states:
                    nearst = min(states, key=lambda s: abs(s.be - main_band[0]))
                    norm = lambda s: s.replace("-", "").replace("_", "").replace(
                        " ", "").replace("/", "").lower()
                    knowledge_total += 1
                    if abs(nearst.be - main_band[0]) <= 0.5:
                        knowledge_pos_ok += 1  # 物理位置吻合（不管命名）
                    hb = norm(main_band[2])
                    if hb and (hb in norm(nearst.name) or norm(nearst.name) in hb):
                        knowledge_hit += 1
                    else:
                        knowledge_miss.append(
                            f"{region_name}:{main_band[2]}@{main_band[0]:.1f}"
                            f"→教材{nearst.name}@{nearst.be:.1f}")
            reg = spe_map.get(region_name)
            if reg is None:
                record_error(errors, fit, "pair", ValueError(f"缺少 {region_name} 原始 SPE 区域"))
                excluded.append(f"{fit}：区域 {region_name} 无对应原始谱")
                continue
            paired += 1
            executed += 1
            rep = reports.get(region_name)
            shift = rep.shift_applied if rep else 0.0
            # 峰位对比
            try:
                peaks = find_peaks(reg, shift=shift)
                if not peaks:
                    raise ValueError("未检出峰，无法执行主比较")
            except Exception as exc:
                record_error(errors, fit, "find-peaks", exc)
                peaks = []
            peak_bes = [p[0] for p in peaks]  # 已按 shift 校准的 BE
            for pos, _area, state in bands:
                if not peak_bes:
                    continue
                # 人工 fit 峰位为 MultiPak 内荷电补偿后的 BE，直接对比（不再加 shift）
                near = min(peak_bes, key=lambda b: abs(b - pos))
                d = abs(near - pos)
                if d <= 2.5:
                    pos_diffs.append(near - pos)
                ours = ""
                if rep:
                    top = rep.assignments[0] if rep.assignments else None
                    ours = f"{top.state}({top.verdict})" if top else "无归属"
                rows.append((folder.name, region_name, state, pos, near,
                             near - pos, ours,
                             state == (main_band[2] if main_band else None)))
                if main_band and state == main_band[2] and d <= 2.5:
                    main_pos_diffs.append(near - pos)
                if state != "Band":  # 空名伴随带（双峰副带）不参与命中率
                    state_total += 1
                    if rep and rep.assignments:
                        norm = lambda s: s.replace("-", "").replace("_", "").replace(
                            " ", "").replace("/", "").lower()
                        hb = norm(state)
                        if any(hb and (hb in norm(a.state) or norm(a.state) in hb)
                               for a in rep.assignments[:3]):
                            state_hit += 1
                    else:
                        miss_states.append(f"{region_name}:{state}")

            # CNN 族定量
            fam = family_of(region_name)
            if fam and bands:
                applicable_quant += 1
                try:
                    if fam not in predictors:
                        md, rd = args.model / fam, args.refs / REFERENCE_DIRS[fam]
                        predictors[fam] = PhasePredictor.load(md, rd)
                    out = predict_calibrated(predictors[fam], reg, shift)
                    human_frac = human_state_fractions(bands)
                    quant_rows.append((folder.name, region_name, fam, human_frac,
                                       dict(zip(out["phases"],
                                                [float(f) for f in out["fractions"]]))))
                except Exception as exc:
                    record_error(errors, fit, "cnn", exc)
            else:
                excluded.append(f"{fit}：{region_name} 无适用 CNN 族（峰位主比较仍保留）")

    # 报告
    lines = ["# PHI 数据库探索比较：AutoXPS（原始 spe）vs 人工解析（.fit）", "",
             f"- 输入：{args.input}；模型根：{args.model}；参考谱根：{args.refs}"]
    lines.append(f"- 对比目录数：{len(dirs)}；配对峰带条目：{len(rows)}")
    if pos_diffs:
        pd_ = np.array(pos_diffs)
        lines.append(f"- 峰位一致性：{len(pd_)} 条配对，平均 |Δ| = {np.abs(pd_).mean():.2f} eV，"
                     f"中位 = {np.median(np.abs(pd_)):.2f} eV，≤0.3 eV 占 {np.mean(np.abs(pd_) <= 0.3) * 100:.0f}%，"
                     f"≤1.0 eV 占 {np.mean(np.abs(pd_) <= 1.0) * 100:.0f}%")
    lines.append(f"- 化学态归属：人工态出现在我们教材金律 top3 的比例 = "
                 f"{ratio_text(state_hit, state_total)}")
    if main_pos_diffs:
        mp = np.abs(np.array(main_pos_diffs))
        lines.append(f"- 主带峰位（每拟合最高面积带，{len(mp)} 条）：平均 |Δ| = {mp.mean():.2f} eV，"
                     f"中位 {np.median(mp):.2f} eV，≤0.3 eV 占 {np.mean(mp <= 0.3) * 100:.0f}%，"
                     f"≤1.0 eV 占 {np.mean(mp <= 1.0) * 100:.0f}%")
    from collections import Counter as _C
    top_miss = _C([s.split(":")[1] for s in miss_states]).most_common(12)
    lines.append(f"- 未命中人工态 top12：{top_miss}")
    lines.append(f"- 知识层最近峰位吻合（人工主带 vs 教材最近态 |ΔBE|≤0.5 eV）："
                 f"{ratio_text(knowledge_pos_ok, knowledge_total)}；不等于化学态正确率")
    lines.append(f"- 知识层命名吻合（最近态名字归一匹配）：{ratio_text(knowledge_hit, knowledge_total)}"
                 f"——剥离 spe 配对与校准，"
                 f"纯比人工命名与教材知识库")
    lines.append(f"- 知识层分歧 top12：{_C(knowledge_miss).most_common(12)}")
    lines.append("")
    lines.append("## 峰位明细（抽样前 40 条）")
    lines.append("| 目录 | 区域 | 人工态 | 人工峰位 | 我们峰位 | Δ(eV) | 我们归属 |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in rows[:40]:
        star = "★" if len(r) > 7 and r[7] else ""
        lines.append(f"| {r[0][:24]} | {r[1]} | {r[2]}{star} | {r[3]:.2f} | {r[4]:.2f} | {r[5]:+.2f} | {r[6]} |")
    if ratio_rows:
        rf = np.array([r[5] for r in ratio_rows])
        lines.append("")
        lines.append("## 元素浓度比对比（A/B：人工 AC 表 vs 我们 spe 面积法·同套 RSF）")
        lines.append(f"- {len(rf)} 组；比值（我们/人工）几何均值 = {np.exp(np.mean(np.log(rf))):.2f}，"
                     f"±50% 内占 {np.mean((rf > 0.67) & (rf < 1.5)) * 100:.0f}%，"
                     f"±2 倍内占 {np.mean((rf > 0.5) & (rf < 2)) * 100:.0f}%")
        lines.append("")
        lines.append("| 目录 | txt | 比 | 人工 A/B | 我们 A/B | 我们/人工 |")
        lines.append("|---|---|---|---|---|---|")
        for folder, tn, ab, h, o, r in ratio_rows[:30]:
            lines.append(f"| {folder[:24]} | {tn[:20]} | {ab} | {h:.2f} | {o:.2f} | {r:.2f} |")
    if quant_rows:
        lines.append("")
        lines.append("## 相定量对比（CNN vs 人工拟合面积占比）")
        lines.append("| 目录 | 区域 | 人工 | AutoXPS(CNN) |")
        lines.append("|---|---|---|---|")
        for folder, rn, fam, hf, af in quant_rows:
            hs = ", ".join(f"{k}:{v * 100:.0f}%" for k, v in sorted(hf.items(), key=lambda x: -x[1]))
            as_ = ", ".join(f"{k}:{v * 100:.0f}%" for k, v in af.items() if v >= 0.03)
            lines.append(f"| {folder[:24]} | {rn}({fam}) | {hs} | {as_} |")
    elif not applicable_quant:
        lines += ["", "## 相定量对比", "", "不适用：配对区域中没有适用的 CNN 族。"]
    else:
        lines += ["", "## 相定量对比", "", f"适用 {applicable_quant} 个案例均未成功，见错误记录。"]
    if not rows:
        record_error(errors, xps_root, "main-comparison", ValueError("无有效主比较行"))
    return finish(lines, errors, excluded, args.output, found, paired, executed)


if __name__ == "__main__":
    raise SystemExit(main())
