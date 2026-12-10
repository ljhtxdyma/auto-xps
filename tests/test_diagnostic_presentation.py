"""描述性诊断的共享解释及实际 Excel 单元格回归。"""
from contextlib import closing
from operator import getitem
from types import SimpleNamespace

import numpy as np
import openpyxl
import pytest
from openpyxl.utils import get_column_letter

from autoxps.core.fit_diagnostics import FitDiagnostics, ParameterBoundHit
from autoxps.core.model import XPSRegion
from autoxps.core.results import (
    RAW_REFERENCE_BASIS, analysis_notes, comparable_fraction_gap, diagnostics_notes,
)
from autoxps.fit.refine import RefineResult
from autoxps.report.xlsx import export_integrated_report, export_report
from contracts import call, raises, require


def _case(name="Co2p", diagnostics=None):
    grid = np.array([780., 781., 782., 783., 784.])
    region = call(XPSRegion, name, grid, np.array([20., 50., 30., 25., 15.]))
    refined = call(RefineResult,
        phases=["A", "B"], fractions=np.array([.4, .6]), shift_eV=.1,
        sigma_eV=0., r_squared=1., grid=grid, model_curve=np.array([.4, 1., .6, .5, .3]),
        fraction_basis=RAW_REFERENCE_BASIS, normalization_peak=50., diagnostics=diagnostics,
    )
    result = {"phases": ["A", "B"], "fractions": [.4, .6], "std": [.01, .02],
              "refined": refined}
    return region, result


def _export(path, region, result, integrated):
    if integrated:
        return call(export_integrated_report, path, [(region, result)])
    cnn = result if result.get("fractions") is not None else None
    return call(export_report, path, region, cnn, result.get("refined"))


def test_exact_fit_diagnostics_are_descriptive_and_undefined_is_not_zero():
    _, result = _case(diagnostics=call(FitDiagnostics, 2, 0., None, None))
    note = call(diagnostics_notes, result["refined"])
    assert "实际拟合点数：2" in note
    assert "峰高归一残差 RMSE：0；" in note
    assert "lag-1 相关：未定义" in note and "Durbin–Watson：未定义" in note
    assert note.count("未定义") == 2
    assert "不是显著性检验或精修置信区间" in note
    assert "重采样可能引入残差自相关" in note
    assert "建议" not in note and "失败" not in note and "拟合不足" not in note
    assert note in call(analysis_notes, result)


@pytest.mark.parametrize("rmse,lag1,dw", [(.001, .99, .01), (.7, -.9, 3.8), (.1, None, 0.)])
def test_residual_metrics_do_not_introduce_arbitrary_quality_thresholds(rmse, lag1, dw):
    note = call(diagnostics_notes, SimpleNamespace(diagnostics=call(FitDiagnostics, 101, rmse, lag1, dw)))
    assert f"RMSE：{rmse:.6g}" in note and f"Durbin–Watson：{dw:.6g}" in note
    assert "建议" not in note and "失败" not in note and "拟合不足" not in note
    assert note.count("未定义") == (1 if lag1 is None else 0)


@pytest.mark.parametrize("parameter,label", [("sigma_eV", "附加展宽 FWHM"), ("bg0", "常数背景 bg0")])
def test_zero_broadening_and_background_boundaries_can_be_valid(parameter, label):
    hit = call(ParameterBoundHit, parameter, "lower", 0., 0., 2., .0002)
    note = call(diagnostics_notes, SimpleNamespace(diagnostics=call(FitDiagnostics, 3, 0., None, None, (hit,))))
    assert label in note and "接近下限" in note
    assert "值=0，约束=[0, 2]，容差=0.0002" in note
    assert "可为有效解" in note and "本条不代表拟合失败" in note
    assert "建议" not in note


@pytest.mark.parametrize("parameter,label", [
    ("shift_eV", "能量漂移"), ("sigma_eV", "附加展宽 FWHM"),
    ("amplitude", "幅度"), ("bg0", "常数背景 bg0"), ("bg1", "线性背景 bg1"),
])
def test_other_parameter_limits_include_actual_bounds_and_descriptive_review(parameter, label):
    hit = call(ParameterBoundHit, parameter, "upper", 7., -7., 7., .0014)
    note = call(diagnostics_notes, SimpleNamespace(diagnostics=call(FitDiagnostics, 101, .02, .8, .4, (hit,))))
    assert label in note and "接近上限" in note
    assert "值=7，约束=[-7, 7]，容差=0.0014" in note
    assert "当前能量窗口与模型复核" in note
    assert "不是通过或失败判据" in note


def test_historical_result_does_not_infer_diagnostics_from_existing_curves():
    _, result = _case()
    old = vars(result["refined"]).copy()
    old.pop("diagnostics")
    result["refined"] = SimpleNamespace(**old)
    assert call(diagnostics_notes, result["refined"]) == "未记录本次诊断；重新分析可生成。"
    note = call(analysis_notes, result)
    assert "未记录本次诊断" in note
    assert "RMSE" not in note and "Durbin" not in note


@pytest.mark.parametrize("integrated", [False, True])
def test_excel_exports_full_case_notes_and_unrounded_diagnostic_values(tmp_path, integrated):
    diagnostic = call(FitDiagnostics, 4, .012345678901, .8765432109, .2345678901)
    region, result = _case("=1+1", diagnostic)
    result["phases"] = result["refined"].phases = ["Cu metal", "CuO"]
    result["fractions"] = [.9, .1]
    result["refined"].r_squared = .92
    out = _export(tmp_path / "notes.xlsx", region, result, integrated)
    with closing(openpyxl.load_workbook(out)) as wb:
        ws = wb["诊断"]
        assert list(ws.values)[0] == ("区域", "实际拟合点数", "峰高归一残差 RMSE",
                                       "残差 lag-1 相关", "Durbin–Watson", "完整分析说明", "数据源",
                                       "源文件 SHA-256", "源文件字节数", "数据工作表")
        values = list(ws.values)[1]
        assert values[:2] == (region.name, 4)  # 实际拟合点数，非原始五点。
        assert values[2:5] == pytest.approx((diagnostic.residual_rmse, diagnostic.residual_lag1,
                                           diagnostic.durbin_watson))
        assert values[5] == call(analysis_notes, result)
        assert "50%" in values[5] and "R² < 0.95" in values[5] and "Cu LMM" in values[5]
        assert values[9] in wb.sheetnames and values[9] != "诊断"  # 数据工作表仍指向实际数据页。
        assert ws["A2"].data_type == "s"  # 诊断新增文本同样关闭公式解释。
        assert ws["A2"].hyperlink is None


@pytest.mark.parametrize("note,height", [
    ("短说明", 90),  # 下限
    ("字" * 300, 105),  # 15 × (0 个换行 + 300 // 50 + 1)；300 // 51 已是 5，字符数阈值不能变
    ("行\n" * 29 + "行", 409),  # 30 行本应 450，封顶 409
])
def test_diagnostics_row_height_follows_the_note_length(tmp_path, monkeypatch, note, height):
    """诊断页说明行的行高随说明长度增长：每个换行和每 50 个字符各计一行，每行 15 磅，
    夹在 90 与 409 之间（409 是 Excel 允许的最大行高）。"""
    from autoxps.report import xlsx

    region, result = _case("Co2p", call(FitDiagnostics, 4, .1, .5, 1.))
    monkeypatch.setattr(xlsx, "analysis_notes", lambda result: note)
    out = _export(tmp_path / "height.xlsx", region, result, False)
    with closing(openpyxl.load_workbook(out)) as wb:
        require("诊断" in wb.sheetnames, "单区域报告应有诊断页")
        assert wb["诊断"].cell(2, 6).value == note
        assert wb["诊断"].row_dimensions[2].height == height


@pytest.mark.parametrize("integrated", [False, True])
def test_excel_source_columns_are_sized_to_show_whole_values(tmp_path, integrated):
    """诊断页新增的三列要能读全：指纹列放得下一个完整的 SHA-256，字节数列放得下 TB 级的字节数，
    数据工作表列放得下它指向的表名。宽度按表头找列、只定下限，不钉具体数值。"""
    region, result = _case("Co2p", call(FitDiagnostics, 4, .1, .5, 1.))
    out = _export(tmp_path / "widths.xlsx", region, result, integrated)
    with closing(openpyxl.load_workbook(out)) as wb:
        ws = wb["诊断"]
        rows = list(ws.values)
        require(len(rows) > 1, "诊断页应有数据行")
        columns = {header: get_column_letter(index) for index, header in enumerate(rows[0], start=1)}

        def width(header):
            letter = call(getitem, columns, header)
            assert letter in ws.column_dimensions, f"{header}列没有设置宽度"
            return ws.column_dimensions[letter].width

        assert width("源文件 SHA-256") >= 64
        assert width("源文件字节数") >= 12
        assert width("数据工作表") >= max(len(str(row[9])) for row in rows[1:])


@pytest.mark.parametrize("integrated", [False, True])
@pytest.mark.parametrize("kind", ["exact", "old", "cnn_only", "raw"])
def test_excel_undefined_and_unrecorded_values_are_blank(tmp_path, integrated, kind):
    diagnostic = call(FitDiagnostics, 2, 0., None, None) if kind == "exact" else None
    region, result = _case(diagnostics=diagnostic)
    if kind in ("cnn_only", "raw"):
        result["refined"] = None
    if kind == "raw":
        result = {"refined": None}
    out = _export(tmp_path / "missing.xlsx", region, result, integrated)
    with closing(openpyxl.load_workbook(out)) as wb:
        row = list(wb["诊断"].values)[1]
        assert row[3:5] == (None, None)
        if kind == "exact":
            assert row[1:3] == (2, 0)
            assert row[5].count("未定义") == 2
        else:
            assert row[1:5] == (None,) * 4
            assert "未记录本次诊断" in row[5] and "重新分析可生成" in row[5]


@pytest.mark.parametrize("integrated", [False, True])
def test_refined_only_export_keeps_diagnostics_without_fabricating_cnn(tmp_path, integrated):
    region, result = _case(diagnostics=call(FitDiagnostics, 2, .1, None, 0.))
    refined_only = {"refined": result["refined"]}
    assert call(comparable_fraction_gap, refined_only) is None
    out = _export(tmp_path / "refined.xlsx", region, refined_only, integrated)
    with closing(openpyxl.load_workbook(out)) as wb:
        row = list(wb["诊断"].values)[1]
        # 行整体错位时按断言报出，不是对数字或空值做 `in` 的 TypeError
        require(len(row) == 10 and isinstance(row[5], str), "诊断页数据行应有十列，第六列是完整分析说明")
        assert "当前仅有精修结果" in row[5] and "最大分数差" not in row[5]
        assert "历史结果" not in row[5]
        assert row[4] == 0
        if integrated:
            assert list(wb["总览"].values)[6][2:5] == (None, None, .4)
        else:
            assert wb["Summary"].cell(7, 1).value == "lmfit 精修 · 精修原参考系数"


@pytest.mark.parametrize("integrated", [False, True])
def test_diagnostic_sheet_name_is_reserved_and_region_data_preserved(tmp_path, integrated):
    region, result = _case("诊断", call(FitDiagnostics, 4, .1, .5, 1.))
    out = _export(tmp_path / "collision.xlsx", region, result, integrated)
    with closing(openpyxl.load_workbook(out)) as wb:
        assert "诊断~2" in wb.sheetnames and "诊断" in wb.sheetnames
        assert len({name.casefold() for name in wb.sheetnames}) == len(wb.sheetnames)
        assert wb["诊断~2"].cell(2, 1).value == region.be[0]
        assert wb["诊断~2"].cell(2, 2).value == region.counts[0]
        assert wb["诊断"].cell(2, 1).value == region.name
        assert wb["诊断"].cell(2, 10).value == "诊断~2"


def test_same_name_diagnostics_point_to_distinct_data_sheets(tmp_path):
    first, result = _case("Co2p", call(FitDiagnostics, 4, .1, .5, 1.))
    second, other = _case("Co2p", call(FitDiagnostics, 4, .2, .4, 1.2))
    for region in (first, second):
        region.meta["source_path"] = str(tmp_path / "same-multiregion.spe")
    second.counts *= 2
    out = call(export_integrated_report, tmp_path / "same.xlsx", [(first, result), (second, other)])
    with closing(openpyxl.load_workbook(out)) as wb:
        rows = list(wb["诊断"].values)[1:]
        assert rows[0][0] == rows[1][0] == "Co2p"
        assert rows[0][6] == rows[1][6] == first.meta["source_path"]
        assert (rows[0][7], rows[1][7]) == ("未记录", "未记录")  # 未导入的谱没有指纹，不补造
        assert (rows[0][9], rows[1][9]) == ("Co2p", "Co2p~2")
        for row, region in zip(rows, (first, second), strict=True):
            counts = [item[1] for item in list(wb[row[9]].values)[1:]]
            np.testing.assert_array_equal(counts, region.counts)


@pytest.mark.parametrize("suffix", [".csv", ".xls"])
def test_integrated_report_rejects_wrong_format_without_overwriting_file(tmp_path, suffix):
    region, result = _case()
    path = tmp_path / ("existing" + suffix)
    path.write_bytes(b"original user data")
    raises(ValueError, export_integrated_report, path, [(region, result)], match="xlsx")
    assert path.read_bytes() == b"original user data"
