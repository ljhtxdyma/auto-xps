"""报告的能量校准、模型幅值、来源与不确定度语义回归。"""
import datetime as _dt
from types import SimpleNamespace
from operator import getitem

import numpy as np
import openpyxl
import pytest
from PIL import Image

from autoxps.core.model import XPSRegion
from autoxps.report.xlsx import export_integrated_report, export_report
from contracts import call, raises, require


def _sheet(book, name):
    """按名称取工作表；工作表不存在时报断言，而不是测试代码里的 KeyError。"""
    require(name in book.sheetnames, f"工作簿应有工作表“{name}”，实际：{book.sheetnames}")
    return book[name]


def _numbers(sheet):
    """数据表从第 2 行起的数值；出现空单元格（数据写错了行或列）按断言报出，而不是 asarray 的 TypeError。"""
    rows = list(sheet.values)[1:]
    require(all(value is not None for row in rows for value in row), "数据表里不应有空单元格")
    return np.asarray(rows, dtype=float)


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
    data = _numbers(_sheet(wb, region.name))
    np.testing.assert_allclose(data[:, 0], region.be + shift)
    np.testing.assert_allclose(data[:, 1], region.counts)
    np.testing.assert_allclose(data[:, 2], region.counts)
    summary = list(_sheet(wb, "Summary").values)
    metadata = {row[0]: row[1] for row in summary if row[0]}
    for label in ("数据源", "能量校准 (eV)", "BE 范围 (eV)", "生成时间", "区域", "数据点数"):
        # 不确定度说明的合并范围若向上延伸，这几行会被合并单元格吞掉：按断言报出，不是测试代码里的 KeyError
        require(label in metadata, f"汇总页应有“{label}”一行")
    assert metadata["区域"] == region.name and metadata["数据点数"] == 3
    stamp = metadata["生成时间"]  # B2：写成别的时间格式、写到别的单元格都报断言
    require(isinstance(stamp, str), "汇总页 B2 应是生成时间")
    assert call(_dt.datetime.strptime, stamp, "%Y-%m-%d %H:%M:%S") <= _dt.datetime.now() + _dt.timedelta(seconds=1)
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
        data = _numbers(_sheet(wb, sheet_name))
        np.testing.assert_allclose(data[:, 0], region.be + shifts[id(region)])
        np.testing.assert_allclose(data[:, 1], region.counts)
    np.testing.assert_allclose(_numbers(_sheet(wb, "Co2p"))[:, 2], first.counts)
    note = overview.cell(5, 1).value
    require(isinstance(note, str), "总览页 A5 应是不确定度说明")
    assert "不是精修置信区间" in note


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
        # 少画一条线时按断言报出，不是测试代码里取下标失败的 IndexError 或解包失败的 ValueError
        require(len(closed_figures) == 1, f"写图后应恰好关闭一张图，实际 {len(closed_figures)} 张")
        fig = call(getitem, closed_figures, 0)
        lines = fig.axes[0].lines
        raw_line, model_line = call(getitem, lines, 0), call(getitem, lines, 1)
        np.testing.assert_allclose(raw_line.get_xdata(), region.be + shift)
        np.testing.assert_allclose(model_line.get_xdata(), result["refined"].grid + shift)
        np.testing.assert_allclose(raw_line.get_ydata(), region.counts)
        np.testing.assert_allclose(model_line.get_ydata(), [20.0, 60.0])
        assert fig.axes[0].xaxis_inverted()
        assert out.is_file()
        with Image.open(out) as image:  # 6 × 4 英寸、150 dpi
            assert image.size == (900, 600)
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
    # 没有单独给出位移的谱按 0 eV 写入总览的“能量校准”列，数据源写在它左边一列
    overview = _sheet(wb, "总览")
    assert [overview.cell(row, 9).value for row in range(7, 7 + 2 * len(names))] == [0.0] * (2 * len(names))
    assert [overview.cell(row, 8).value for row in (7, 9, 11, 13, 15)] == [
        region.meta["source"] for region, _ in regions_and_results]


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


def test_diagnostics_sheet_freezes_the_header_row_and_the_region_column(tmp_path):
    """诊断页冻结首行和首列（窗格在 B2）：滚动时区域名和表头保持可见。"""
    packed = call(_analysis)
    region, result = call(getitem, packed, 0), call(getitem, packed, 1)
    out = call(export_report, tmp_path / "single.xlsx", region, result, result["refined"])
    wb = openpyxl.load_workbook(out)
    assert _sheet(wb, "诊断").freeze_panes == "B2"


def test_integrated_report_numbers_repeated_long_names_within_31_characters(tmp_path):
    """工作表名不超过 31 个字符：重名加序号时先截短原名再接序号，截短后的名字互不相同。"""
    name = "Co2p-" + "x" * 26
    regions_and_results = [_analysis(name=name) for _ in range(3)]
    out = call(export_integrated_report, tmp_path / "long.xlsx", regions_and_results)
    wb = openpyxl.load_workbook(out)
    assert wb.sheetnames == ["总览", name, name[:29] + "~2", name[:29] + "~3", "诊断"]
    assert max(len(sheet_name) for sheet_name in wb.sheetnames) == 31
def _layout(sheet):
    """读回一张工作表的版式：合并区域、冻结窗格、设了高度的行、各列范围（首列, 末列，从 1 数）的列宽整数部分。"""
    return (
        sorted(str(merged) for merged in sheet.merged_cells.ranges),
        sheet.freeze_panes,
        {row: int(dimensions.height) for row, dimensions in sheet.row_dimensions.items()
         if dimensions.height},
        {(column.min, column.max): int(column.width) for column in sheet.column_dimensions.values()},
    )


def test_integrated_report_overview_layout_keeps_the_header_visible_and_the_columns_readable(tmp_path):
    """总览页版式：不确定度说明合并 A5:I5（行高 64），表头及其上方各行冻结（窗格在 A7），各列宽度按列读回。"""
    packed = call(_analysis)
    region, result = call(getitem, packed, 0), call(getitem, packed, 1)
    out = call(export_integrated_report, tmp_path / "layout.xlsx", [(region, result)])
    wb = openpyxl.load_workbook(out)
    assert _layout(_sheet(wb, "总览")) == (
        ["A5:I5"], "A7", {5: 64},
        {(1, 1): 20, (2, 2): 22, (3, 7): 18, (8, 8): 48, (9, 9): 18, (10, 10): 24},
    )
    assert _layout(_sheet(wb, "Co2p")) == ([], None, {}, {(1, 1): 18, (2, 3): 12})


def test_integrated_report_identify_sheet_freezes_its_header_and_widens_the_verdict(tmp_path):
    """元素归属页版式：首行冻结（窗格在 A2）；区域、元素、实测 BE 三列 18，化学态 26，判定 60。"""
    identify_rows = [("C1s", "C", "284.9", "金刚石碳(Carbon)", "0.3", "高可信")]
    out = call(export_integrated_report, tmp_path / "identify.xlsx", [], identify_rows)
    wb = openpyxl.load_workbook(out)
    assert _sheet(wb, "元素归属").max_row == 2
    assert _layout(_sheet(wb, "元素归属")) == (
        [], "A2", {}, {(1, 3): 18, (4, 4): 26, (6, 6): 60},
    )


def test_single_report_summary_layout_keeps_the_long_notes_readable(tmp_path):
    """Summary 页版式：不确定度说明合并第 19 行的 A:C（行高 90），其下的变换链在第 20 行（行高 120）；A、B、C 列宽 35、36、20。
    行号按两个相的 CNN 结果和两个相的精修结果数出来。"""
    packed = call(_analysis)
    region, result = call(getitem, packed, 0), call(getitem, packed, 1)
    out = call(export_report, tmp_path / "single.xlsx", region, result, result["refined"])
    wb = openpyxl.load_workbook(out)
    summary = _sheet(wb, "Summary")
    assert summary.cell(20, 1).value == "变换链"
    assert _layout(summary) == (
        ["A19:C19"], None, {19: 90, 20: 120}, {(1, 1): 35, (2, 2): 36, (3, 3): 20},
    )


def test_single_report_without_a_shift_keeps_the_measured_axis(tmp_path):
    """不传 energy_shift 的单区域报告：数据页写原始结合能，汇总页的能量校准是 0。"""
    packed = call(_analysis)
    region, _ = call(getitem, packed, 0), call(getitem, packed, 1)
    out = call(export_report, tmp_path / "unshifted.xlsx", region, None, None)
    wb = openpyxl.load_workbook(out)
    data = _numbers(_sheet(wb, region.name))
    np.testing.assert_array_equal(data[:, 0], region.be)
    np.testing.assert_array_equal(data[:, 1], region.counts)
    summary = {row[0]: row[1] for row in _sheet(wb, "Summary").values if row[0]}
    require("能量校准 (eV)" in summary, "汇总页应有“能量校准 (eV)”一行")
    assert summary["能量校准 (eV)"] == 0.0


def test_overview_and_summary_round_r_squared_to_four_places_and_the_shift_to_three(tmp_path):
    """R² 保留 4 位小数、拟合漂移保留 3 位，总览里只写在该区域的第一行；单区域汇总页的位数相同。"""
    packed = call(_analysis)
    region, result = call(getitem, packed, 0), call(getitem, packed, 1)
    result["refined"].r_squared, result["refined"].shift_eV = 0.98766, 0.1234
    out = call(export_integrated_report, tmp_path / "integrated.xlsx", [(region, result)])
    wb = openpyxl.load_workbook(out)
    overview = _sheet(wb, "总览")
    assert (overview.cell(7, 6).value, overview.cell(7, 7).value) == (0.9877, 0.123)
    assert overview.cell(8, 6).value in (None, "") and overview.cell(8, 7).value in (None, "")  # 只写在首行
    out = call(export_report, tmp_path / "single.xlsx", region, result, result["refined"])
    wb = openpyxl.load_workbook(out)
    summary = {row[0]: row[1] for row in _sheet(wb, "Summary").values if row[0]}
    require({"拟合漂移 (eV)", "R²"} <= set(summary), "汇总页应有拟合漂移和 R² 两行")
    assert (summary["拟合漂移 (eV)"], summary["R²"]) == (0.123, 0.9877)


def test_uncertainty_note_lists_its_three_parts_one_per_line():
    """不确定度说明：CNN 标准差的含义、适用范围、验证说明各占一行，末尾没有换行。"""
    from autoxps.core.results import SCOPE_NOTE, VALIDATION_NOTE
    from autoxps.report import xlsx

    note = call(getattr, xlsx, "_UNCERTAINTY_NOTE")
    lines = note.split("\n")
    assert len(lines) == 3 and not note.endswith("\n")
    assert lines[0].startswith("CNN采样标准差反映 MC-Dropout 采样波动") and lines[0].endswith("请重新分析后比较。")
    assert lines[1] == SCOPE_NOTE and lines[2] == VALIDATION_NOTE


def test_sheet_name_search_numbers_collisions_up_to_the_number_that_is_free():
    """工作表名唯一化：不重名时原名不动；重名依次试 ~2、~3……直到不重名为止；短名字自身带的 ~2 后面再接一个；
    恰好 31 个字符、以 ~2 结尾的名字，它的 ~2 候选与原名相同，要试到 ~3；已用名再多也能在有限步内找到不重名的名字。"""
    from autoxps.report.xlsx import _unique_sheet_name

    assert call(_unique_sheet_name, "Co2p", set()) == "Co2p"
    assert call(_unique_sheet_name, "Co2p", {"CO2P"}) == "Co2p~2"
    assert call(_unique_sheet_name, "Co2p", {"Co2p", "co2p~2", "Co2p~3"}) == "Co2p~4"
    assert call(_unique_sheet_name, "Co2p~2", {"Co2p~2"}) == "Co2p~2~2"
    full = "Co2p" + "x" * 25 + "~2"  # 31 个字符
    assert len(full) == 31 and call(_unique_sheet_name, full, {full}) == full[:29] + "~3"
    assert call(_unique_sheet_name, full, {full, full[:29] + "~3"}) == full[:29] + "~4"
    used = {"Co2p", *[f"Co2p~{i}" for i in range(2, 12)]}
    assert call(_unique_sheet_name, "Co2p", used) == "Co2p~12"
    assert call(_unique_sheet_name, "Co2p", used) == "Co2p~13"  # 上一次的结果记入了已用名
