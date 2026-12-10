"""Excel 报告导出（xlsxwriter + matplotlib Agg 图）。"""
from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 报告渲染不依赖显示/Qt

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xlsxwriter  # noqa: E402

from autoxps.core.model import XPSRegion  # noqa: E402
from autoxps.core.processing import processing_notes  # noqa: E402
from autoxps.core.provenance import BYTES_KEY, SHA256_KEY  # noqa: E402
from autoxps.core.results import (  # noqa: E402
    SCOPE_NOTE, VALIDATION_NOTE, aligned_refined_fractions, analysis_notes, model_counts_scale,
    refined_fraction_label,
)

# 三段说明各占一行；写成 join 而不是用 + 连接：模块级表达式里的运算符一旦变异，导入就会失败
_UNCERTAINTY_NOTE = "\n".join((
    "CNN采样标准差反映 MC-Dropout 采样波动，不是精修置信区间；精修不确定度未计算。"
    "旧峰归一权重保留历史数字，与 CNN 基准不同，请重新分析后比较。",
    SCOPE_NOTE,
    VALIDATION_NOTE,
))
_UNRECORDED = "未记录"


def _source_path(region: XPSRegion) -> str:
    return str(region.meta.get("source_path") or region.meta.get("source", ""))


def export_report(
    path: str | Path,
    region: XPSRegion,
    cnn: dict | None,
    refined,  # RefineResult | None（避免 GUI 层循环导入用鸭子类型）
    energy_shift: float = 0.0,
) -> Path:
    """导出单区域分析报告：数据表 + Summary + 拟合图。"""
    path = Path(path)
    if path.suffix.lower() != ".xlsx":
        raise ValueError("报告仅支持 .xlsx 扩展名")
    png_path = _write_figure(
        path.parent / f"{path.stem}.png", region, refined, energy_shift=energy_shift,
    )
    wb = xlsxwriter.Workbook(str(path), {"strings_to_formulas": False, "strings_to_urls": False})
    try:
        sheet = _unique_sheet_name(region.name, {"Summary", "诊断"})
        _write_data_sheet(wb, region, refined, sheet_name=sheet, energy_shift=energy_shift)
        _write_diagnostics_sheet(wb, [(region, _report_result(cnn, refined))], [sheet])
        _write_summary_sheet(wb, region, cnn, refined, png_path, energy_shift=energy_shift)
    finally:
        wb.close()
    return path


def export_integrated_report(
    path: str | Path,
    region_results: list[tuple[XPSRegion, dict]],
    identify_rows: list[tuple] | None = None,
    energy_shifts: dict[int, float] | None = None,
) -> Path:
    """整合报告：全部已分析区域 + 元素归属总表 + 样品级总览。

    region_results：[(区域, 分析结果 dict)]（结果含 phases/fractions/std/
    refined，与 GUI 一键分析输出同构）；identify_rows：教材金律归属表行
    （区域, 元素, 实测BE, top 态, z, verdict）——为空则略过归属页。
    energy_shifts 按 id(region) 保存能量校准；归属行的实测 BE 已由调用者校准。
    """
    path = Path(path)
    if path.suffix.lower() != ".xlsx":
        raise ValueError("报告仅支持 .xlsx 扩展名")
    if not region_results and not identify_rows:
        raise ValueError("没有可导出的分析结果")
    energy_shifts = energy_shifts or {}
    region_results = [(region, _report_result(result, result.get("refined")))
                      for region, result in region_results]
    wb = xlsxwriter.Workbook(str(path), {"strings_to_formulas": False, "strings_to_urls": False})
    try:
        _write_overview_sheet(wb, region_results, energy_shifts=energy_shifts)
        used: set[str] = {"总览", "元素归属", "诊断"}
        data_sheets = []
        for region, result in region_results:
            refined = result.get("refined")
            sheet = _unique_sheet_name(region.name, used)
            data_sheets.append(sheet)
            _write_data_sheet(
                wb, region, refined, sheet_name=sheet,
                energy_shift=energy_shifts.get(id(region), 0.0),
            )
        _write_diagnostics_sheet(wb, region_results, data_sheets)
        if identify_rows:
            _write_identify_sheet(wb, identify_rows)
    finally:
        wb.close()
    return path


def _report_result(cnn, refined) -> dict:
    """统一解释输入；仅精修导出不补造 CNN 分数。"""
    result = dict(cnn or {})
    result.setdefault("phases", list(getattr(refined, "phases", [])))
    result["refined"] = refined
    return result


def _write_diagnostics_sheet(wb, region_results, data_sheets) -> None:
    """逐区域保存与界面一致的完整说明、可读取的数值诊断及源文件指纹。"""
    ws = wb.add_worksheet("诊断")
    bold = wb.add_format({"bold": True})
    wrapped = wb.add_format({"text_wrap": True, "valign": "top"})
    ws.write_row(0, 0, ["区域", "实际拟合点数", "峰高归一残差 RMSE",
                        "残差 lag-1 相关", "Durbin–Watson", "完整分析说明", "数据源",
                        "源文件 SHA-256", "源文件字节数", "数据工作表"], bold)
    fields = ("n_points", "residual_rmse", "residual_lag1", "durbin_watson")
    for row, (region, result) in enumerate(region_results, start=1):
        diagnostics = getattr(result.get("refined"), "diagnostics", None)
        values = [getattr(diagnostics, field, None) for field in fields]
        notes = analysis_notes(result)
        ws.write_row(row, 0, [region.name, *values, notes, _source_path(region),
                              region.meta.get(SHA256_KEY) or _UNRECORDED,
                              region.meta.get(BYTES_KEY, _UNRECORDED), data_sheets[row - 1]], wrapped)
        ws.set_row(row, min(409, max(90, 15 * ((notes.count("\n") + len(notes) // 50) + 1))))
    ws.set_column(0, 0, 24)
    ws.set_column(1, 4, 23)
    ws.set_column(5, 5, 110)
    ws.set_column(6, 6, 48)
    ws.set_column(7, 7, 66)  # 64 位十六进制加内边距
    ws.set_column(8, 8, 14)
    ws.set_column(9, 9, 24)
    ws.freeze_panes(1, 1)


def _unique_sheet_name(name: str, used: set[str]) -> str:
    """Excel 工作表名唯一化（≤31 字符，重名加序号，清洗非法字符）。"""
    safe = re.sub(r"[\[\]:*?/\\\x00-\x1f]", "-", name).strip("'")[:31].rstrip("'") or "区域"
    used_folded = {existing.casefold() for existing in used}
    if safe.casefold() not in used_folded:
        used.add(safe)
        return safe
    # 候选 safe~2、safe~3……互不相同，已用名只有 len(used) 个：查 len(used) + 1 个候选必有不重名的
    for i in range(2, len(used) + 3):
        suffix = f"~{i}"
        candidate = f"{safe[:31 - len(suffix)]}{suffix}"
        if candidate.casefold() not in used_folded:
            used.add(candidate)
            return candidate
    raise AssertionError("工作表名唯一化没有在有限个候选里找到不重名的名字")


def _write_overview_sheet(wb, region_results, energy_shifts=None) -> None:
    ws = wb.add_worksheet("总览")
    bold = wb.add_format({"bold": True})
    ws.write(0, 0, "AutoXPS 整合分析报告", bold)
    ws.write(1, 0, "生成时间")
    ws.write(1, 1, _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    ws.write(2, 0, "作者")
    ws.write(2, 1, "苏州国家实验室-分析测试与仪器平台  刘嘉辉 / 胡云")
    ws.write(3, 0, "已分析区域")
    ws.write(3, 1, len(region_results))
    note_format = wb.add_format({"text_wrap": True, "font_color": "#555555"})
    ws.merge_range(4, 0, 4, 8, _UNCERTAINTY_NOTE, note_format)
    ws.set_row(4, 64)
    headers = ["区域", "相", "CNN分数", "CNN采样标准差", "精修分数", "精修R²",
               "拟合漂移(eV)", "数据源", "能量校准(eV)", "精修系数基准"]
    for col, h in enumerate(headers):
        ws.write(5, col, h, bold)
    row = 6
    energy_shifts = energy_shifts or {}
    for region, result in region_results:
        row = _write_overview_region(
            ws, row, region, result, energy_shift=energy_shifts.get(id(region), 0.0),
        )
    ws.set_column(0, 0, 20)
    ws.set_column(1, 1, 22)
    ws.set_column(2, 6, 18)
    ws.set_column(7, 7, 48)
    ws.set_column(8, 8, 18)
    ws.set_column(9, 9, 24)
    ws.freeze_panes(6, 0)


def _write_overview_region(ws, row: int, region, result, energy_shift: float) -> int:
    """总览页写一个区域的各相行，返回下一可用行。"""
    refined = result.get("refined")
    fractions, r2, shift = {}, "", ""
    if refined is not None:
        fractions = dict(zip(result["phases"], aligned_refined_fractions(result)))
        r2, shift = round(refined.r_squared, 4), round(refined.shift_eV, 3)
    for i, phase in enumerate(result["phases"]):
        shared = (region.name, r2, shift) if i == 0 else ("", "", "")
        ws.write_row(row, 0, [
            shared[0], phase, _report_value(result, "fractions", i), _report_value(result, "std", i),
            fractions.get(phase, ""), shared[1], shared[2],
            _source_path(region), float(energy_shift),
            refined_fraction_label(refined),
        ])
        row += 1
    return row


def _report_value(result: dict, field: str, index: int):
    values = result.get(field)
    return "" if values is None else float(values[index])


def _write_identify_sheet(wb, identify_rows) -> None:
    ws = wb.add_worksheet("元素归属")
    bold = wb.add_format({"bold": True})
    headers = ["区域", "元素", "实测BE(eV)", "最可能化学态", "z(RMS)", "判定"]
    for col, h in enumerate(headers):
        ws.write(0, col, h, bold)
    for row, values in enumerate(identify_rows, start=1):
        for col, v in enumerate(values):
            ws.write(row, col, v)
    ws.set_column(0, 2, 18)
    ws.set_column(3, 3, 26)
    ws.set_column(5, 5, 60, wb.add_format({"text_wrap": True, "valign": "top"}))
    ws.freeze_panes(1, 0)


def _write_data_sheet(
    wb, region: XPSRegion, refined, energy_shift: float, sheet_name: str | None = None,
) -> None:
    ws = wb.add_worksheet((sheet_name or region.name)[:31])
    headers = ["Binding Energy (eV)", "Counts"]
    if refined is not None:
        headers.append("Model")
    for col, h in enumerate(headers):
        ws.write(0, col, h)
    for i, (be, c) in enumerate(zip(region.be, region.counts), start=1):
        ws.write(i, 0, float(be + energy_shift))
        ws.write(i, 1, float(c))
    if refined is not None:
        # 模型在精修网格上，插值到区域 BE 轴（两者点数/范围可能不同）
        model_on_region = np.interp(
            region.be, refined.grid, refined.model_curve * model_counts_scale(region, refined)
        )
        for i, model in enumerate(model_on_region, start=1):
            ws.write(i, 2, float(model))
    ws.set_column(0, 0, 18)
    ws.set_column(1, 2, 12)


def _write_summary_sheet(
    wb, region: XPSRegion, cnn, refined, png_path: Path, energy_shift: float,
) -> None:
    ws = wb.add_worksheet("Summary")
    bold = wb.add_format({"bold": True})
    ws.write(0, 0, "AutoXPS 分析报告", bold)
    ws.write(1, 0, "生成时间")
    ws.write(1, 1, _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    ws.write(2, 0, "区域")
    ws.write(2, 1, region.name)
    ws.write(3, 0, "数据点数")
    ws.write(3, 1, region.n_points)
    ws.write(4, 0, "BE 范围 (eV)")
    ws.write(4, 1, f"{region.be[0] + energy_shift:.2f} – {region.be[-1] + energy_shift:.2f}")
    row = 6
    if cnn is not None:
        ws.write(row, 0, "CNN 相定量（MC-Dropout）", bold)
        ws.write(row, 1, "CNN分数", bold)
        ws.write(row, 2, "CNN采样标准差", bold)
        row += 1
        for phase, f, s in zip(cnn["phases"], cnn["fractions"], cnn["std"]):
            ws.write(row, 0, phase)
            ws.write(row, 1, float(f))
            ws.write(row, 2, float(s))
            row += 1
    if refined is not None:
        ws.write(row, 0, "lmfit 精修 · " + refined_fraction_label(refined), bold)
        row += 1
        for phase, f in zip(refined.phases, refined.fractions):
            ws.write(row, 0, phase)
            ws.write(row, 1, float(f))
            row += 1
        ws.write(row, 0, "拟合漂移 (eV)")
        ws.write(row, 1, round(refined.shift_eV, 3))
        row += 1
        ws.write(row, 0, "R²")
        ws.write(row, 1, round(refined.r_squared, 4))
        row += 1
    row = _write_summary_context(wb, ws, row, region, energy_shift=energy_shift,
                                 processing=(cnn or {}).get("processing"))
    if png_path.exists():
        ws.insert_image(row + 1, 0, str(png_path))


def _write_summary_context(
    wb, ws, row: int, region, energy_shift: float, processing=None,
) -> int:
    """保留结果表原有行位置，随后追加数据来源、源文件指纹、解释说明与变换链。"""
    ws.write(row, 0, "数据源")
    ws.write(row, 1, _source_path(region))
    ws.write(row + 1, 0, "能量校准 (eV)")
    ws.write(row + 1, 1, float(energy_shift))
    ws.write(row + 2, 0, "源文件 SHA-256")
    ws.write(row + 2, 1, region.meta.get(SHA256_KEY) or _UNRECORDED)
    ws.write(row + 3, 0, "源文件字节数")
    ws.write(row + 3, 1, region.meta.get(BYTES_KEY, _UNRECORDED))
    note_format = wb.add_format({"text_wrap": True, "font_color": "#555555"})
    ws.merge_range(row + 4, 0, row + 4, 2, _UNCERTAINTY_NOTE, note_format)
    ws.set_row(row + 4, 90)
    ws.write(row + 5, 0, "变换链")
    ws.write(row + 5, 1, processing_notes({"processing": processing}),
             wb.add_format({"text_wrap": True, "valign": "top"}))
    ws.set_row(row + 5, 120)
    ws.set_column(0, 0, 35)
    ws.set_column(1, 1, 36)
    ws.set_column(2, 2, 20)
    return row + 6


def _write_figure(
    png_path: Path, region: XPSRegion, refined, energy_shift: float,
) -> Path:
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    ax.plot(region.be + energy_shift, region.counts, "k-", lw=1, label="Raw")
    if refined is not None:
        model = refined.model_curve * model_counts_scale(region, refined)
        ax.plot(refined.grid + energy_shift, model, "r-", lw=1, label="Model (refined)")
    ax.invert_xaxis()
    ax.set_xlabel("Binding Energy (eV)")
    ax.set_ylabel("Counts")
    ax.legend()
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)
    return png_path
