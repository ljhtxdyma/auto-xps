"""报告的能量校准、模型幅值、来源与不确定度语义回归。"""
from types import SimpleNamespace
from operator import getitem

import numpy as np
import openpyxl
import pytest

from autoxps.core.model import XPSRegion
from autoxps.report.xlsx import export_integrated_report, export_report
from contracts import call, raises, require


def _sheet(book, name):
    """按名称取工作表；工作表不存在时报断言，而不是测试代码里的 KeyError。"""
    require(name in book.sheetnames, f"工作簿应有工作表“{name}”，实际：{book.sheetnames}")
    return book[name]


def _analysis(name="Co2p", source="sample.csv"):
    region = call(XPSRegion,
        name=name, be=np.array([780.0, 781.0, 782.0]),
        counts=np.array([20.0, 40.0, 60.0]), meta={"source": source},
    )
    refined = SimpleNamespace(
        phases=["oxide", "metal"], fractions=np.array([0.8, 0.2]),
        shift_eV=0.25, r_squared=0.998,
        grid=np.array([780.0, 782.0]), model_curve=np.array([0.2, 0.6]),
        normalization_peak=100.0,
    )
    result = {
        "phases": ["metal", "oxide"], "fractions": [0.35, 0.65],
        "std": [0.04, 0.05], "refined": refined,
    }
    return region, result


def test_integrated_report_rejects_ambiguous_phase_assignment(tmp_path):
    packed = call(_analysis)
    region, result = call(getitem, packed, 0), call(getitem, packed, 1)
    result["refined"].phases = ["metal", "metal"]
    raises(ValueError, export_integrated_report, tmp_path / "invalid.xlsx", [(region, result)], match="相")


@pytest.mark.parametrize("shift", [-1.3, 0.0, 2.1])
def test_single_report_calibrates_axis_without_shifting_or_rescaling_model(tmp_path, shift):
    packed = call(_analysis, source="sample-A/Co2p.csv")
    region, result = call(getitem, packed, 0), call(getitem, packed, 1)
    region.meta["source_path"] = "resolved-sample-A/Co2p.csv"
    out = call(export_report,
        tmp_path / "single.xlsx", region, result, result["refined"], energy_shift=shift,
    )
    wb = openpyxl.load_workbook(out)
    data = np.asarray(list(_sheet(wb, region.name).values)[1:], dtype=float)
    np.testing.assert_allclose(data[:, 0], region.be + shift)
    np.testing.assert_allclose(data[:, 1], region.counts)
    np.testing.assert_allclose(data[:, 2], region.counts)
    summary = list(_sheet(wb, "Summary").values)
    metadata = {row[0]: row[1] for row in summary if row[0]}
    for label in ("数据源", "能量校准 (eV)", "BE 范围 (eV)"):
        # 不确定度说明的合并范围若向上延伸，这几行会被合并单元格吞掉：按断言报出，不是测试代码里的 KeyError
        require(label in metadata, f"汇总页应有“{label}”一行")
    assert metadata["数据源"] == region.meta["source_path"]
    assert metadata["能量校准 (eV)"] == shift
    assert metadata["BE 范围 (eV)"] == f"{780 + shift:.2f} – {782 + shift:.2f}"
    text = " ".join(str(value) for row in summary for value in row if value)
    assert "CNN采样标准差" in text
    assert "不是精修置信区间" in text and "精修不确定度未计算" in text
    assert out.with_suffix(".png").is_file()


def test_integrated_report_separates_methods_and_tracks_each_sources_calibration(tmp_path):
    packed = call(_analysis, source="first/Co2p.csv")
    first, result = call(getitem, packed, 0), call(getitem, packed, 1)
    packed = call(_analysis, source="second/Co2p.csv")
    second, other_result = call(getitem, packed, 0), call(getitem, packed, 1)
    second.meta["source_path"] = "resolved-second/Co2p.csv"
    other_result["fractions"] = [0.1, 0.9]
    other_result["refined"] = None
    shifts = {id(first): 1.2, id(second): -0.8}
    out = call(export_integrated_report,
        tmp_path / "integrated.xlsx", [(first, result), (second, other_result)],
        energy_shifts=shifts,
    )
    wb = openpyxl.load_workbook(out)
    overview = _sheet(wb, "总览")
    assert [overview.cell(6, c).value for c in range(1, 10)] == [
        "区域", "相", "CNN分数", "CNN采样标准差", "精修分数", "精修R²",
        "拟合漂移(eV)", "数据源", "能量校准(eV)",
    ]
    rows = list(overview.values)
    assert rows[6][2:5] == (0.35, 0.04, 0.2)
    assert rows[7][2:5] == (0.65, 0.05, 0.8)
    assert rows[8][2:5] == (0.1, 0.04, None)
    assert rows[9][2:5] == (0.9, 0.05, None)
    for row, source, shift in [(6, first.meta["source"], 1.2),
                               (7, first.meta["source"], 1.2),
                               (8, second.meta["source_path"], -0.8),
                               (9, second.meta["source_path"], -0.8)]:
        assert rows[row][7:9] == (source, shift)
    for sheet_name, region in [("Co2p", first), ("Co2p~2", second)]:
        data = np.asarray(list(_sheet(wb, sheet_name).values)[1:], dtype=float)
        np.testing.assert_allclose(data[:, 0], region.be + shifts[id(region)])
        np.testing.assert_allclose(data[:, 1], region.counts)
    np.testing.assert_allclose(
        np.asarray(list(_sheet(wb, "Co2p").values)[1:], dtype=float)[:, 2], first.counts,
    )
    assert "不是精修置信区间" in overview.cell(5, 1).value


@pytest.mark.parametrize("shift", [-0.7, 1.1])
def test_report_figure_shifts_both_energy_axes_and_preserves_fitted_counts(tmp_path, monkeypatch, shift):
    from autoxps.report import xlsx

    packed = call(_analysis)
    region, result = call(getitem, packed, 0), call(getitem, packed, 1)
    closed_figures = []
    original_close = xlsx.plt.close
    monkeypatch.setattr(xlsx.plt, "close", closed_figures.append)
    out = tmp_path / "figure.png"
    try:
        call(xlsx._write_figure, out, region, result["refined"], energy_shift=shift)
        fig = closed_figures[-1]
        raw_line, model_line = fig.axes[0].lines
        np.testing.assert_allclose(raw_line.get_xdata(), region.be + shift)
        np.testing.assert_allclose(model_line.get_xdata(), result["refined"].grid + shift)
        np.testing.assert_allclose(raw_line.get_ydata(), region.counts)
        np.testing.assert_allclose(model_line.get_ydata(), [20.0, 60.0])
        assert fig.axes[0].xaxis_inverted()
        assert out.is_file()
    finally:
        for fig in closed_figures:
            original_close(fig)


@pytest.mark.parametrize("name", ["Summary", "SUMMARY", "'Co:2p/scan*?'", "'", "x" * 30 + "'tail"])
def test_single_report_sanitizes_data_sheet_and_reserves_summary(tmp_path, name):
    packed = call(_analysis, name=name)
    region, _ = call(getitem, packed, 0), call(getitem, packed, 1)
    out = call(export_report, tmp_path / "names.xlsx", region, None, None)
    wb = openpyxl.load_workbook(out)
    assert len(wb.sheetnames) == 3
    assert "诊断" in wb.sheetnames
    assert wb.sheetnames[-1] == "Summary"
    data_name = wb.sheetnames[0]
    assert data_name.casefold() != "summary"
    assert 0 < len(data_name) <= 31
    assert not any(c in data_name for c in "[]:*?/\\")
    assert not data_name.startswith("'") and not data_name.endswith("'")


def test_integrated_report_case_insensitive_names_and_default_shifts(tmp_path):
    names = ["Co2p", "CO2P", "总览", "元素归属", "[]:*?/\\"]
    regions_and_results = [_analysis(name=name) for name in names]
    out = call(export_integrated_report, tmp_path / "names.xlsx", regions_and_results)
    wb = openpyxl.load_workbook(out)
    expected_data_sheets = ["Co2p", "CO2P~2", "总览~2", "元素归属~2", "-------"]
    assert wb.sheetnames == ["总览", *expected_data_sheets, "诊断"]
    assert _sheet(wb, "诊断").cell(1, 1).value == "区域"
    assert _sheet(wb, "诊断").max_row == len(names) + 1
    assert len({name.casefold() for name in wb.sheetnames}) == len(wb.sheetnames)
    assert "CO2P~2" in wb.sheetnames and "总览~2" in wb.sheetnames
    for sheet_name in expected_data_sheets:
        ws = _sheet(wb, sheet_name)
        assert ws.cell(2, 1).value == 780.0
def test_integrated_report_numbers_repeated_names_in_order(tmp_path):
    """同名区域依次加 ~2、~3……序号递增。"""
    regions_and_results = [_analysis(name="Co2p") for _ in range(3)]
    out = call(export_integrated_report, tmp_path / "names.xlsx", regions_and_results)
    wb = openpyxl.load_workbook(out)
    assert wb.sheetnames == ["总览", "Co2p", "Co2p~2", "Co2p~3", "诊断"]


def test_diagnostics_sheet_column_widths(tmp_path):
    """诊断页列宽：区域 24，四个数值列同为 23，说明 110，数据源 48，指纹 66，字节数 14，数据工作表 24。
    读回的宽度带固定内边距（约 0.71），比较整数部分。"""
    packed = call(_analysis)
    region, result = call(getitem, packed, 0), call(getitem, packed, 1)
    out = call(export_report, tmp_path / "single.xlsx", region, result, result["refined"])
    wb = openpyxl.load_workbook(out)
    widths = {(column.min, column.max): int(column.width)
              for column in _sheet(wb, "诊断").column_dimensions.values()}
    assert widths == {(1, 1): 24, (2, 5): 23, (6, 6): 110, (7, 7): 48,
                      (8, 8): 66, (9, 9): 14, (10, 10): 24}
