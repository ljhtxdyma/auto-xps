"""报告导出测试。"""
from pathlib import Path

import numpy as np
from pathlib import Path

DATA = Path(__file__).parent / "data"
import openpyxl
import pytest

from autoxps.core.model import XPSRegion
from autoxps.fit.refine import RefineResult
from autoxps.report.xlsx import export_report
from contracts import call, raises, require

REFS = Path(__file__).parents[1] / "data" / "references"


def _region():
    be = np.linspace(770.0, 840.0, 701)
    counts = 100 * np.exp(-((be - 780) ** 2) / 2) + 10
    return call(XPSRegion, name="Co2p", be=be, counts=counts)


def _refined(grid):
    return call(RefineResult,
        phases=["Co metal", "Co3O4", "CoO"],
        fractions=np.array([0.2, 0.5, 0.3]),
        shift_eV=0.5,
        sigma_eV=0.4,
        r_squared=0.987,
        model_curve=np.linspace(0, 1, len(grid)),
        grid=grid,
    )


def test_export_report_writes_sheets_and_values(tmp_path):
    region = _region()
    refined = _refined(region.be)
    cnn = {
        "phases": ["Co metal", "Co3O4", "CoO"],
        "fractions": np.array([0.25, 0.45, 0.30]),
        "std": np.array([0.02, 0.03, 0.02]),
    }
    out = tmp_path / "report.xlsx"
    call(export_report, out, region, cnn, refined)
    wb = openpyxl.load_workbook(out)
    assert "Summary" in wb.sheetnames
    assert any(s.startswith("Co2p") for s in wb.sheetnames)
    ws = wb["Summary"]
    texts = [str(c.value) for row in ws.iter_rows() for c in row if c.value]
    assert any("CoO" in t for t in texts)
    assert any("0.987" in t or "0.99" in t for t in texts)
    # Summary 关键字段逐格（时间戳外全锁定）
    assert ws.cell(1, 1).value == "AutoXPS 分析报告"
    assert ws.cell(2, 1).value == "生成时间"
    assert ws.cell(3, 1).value == "区域"
    assert ws.cell(4, 1).value == "数据点数"
    assert ws.cell(5, 1).value == "BE 范围 (eV)"
    assert ws.cell(3, 2).value == region.name
    assert ws.cell(4, 2).value == region.n_points
    assert ws.cell(5, 2).value == f"{region.be[0]:.2f} – {region.be[-1]:.2f}"
    assert ws.cell(7, 1).value == "CNN 相定量（MC-Dropout）"
    assert ws.cell(7, 2).value == "CNN分数"
    assert ws.cell(7, 3).value == "CNN采样标准差"
    assert ws.cell(8, 1).value == "Co metal" and ws.cell(8, 2).value == 0.25
    assert ws.cell(9, 1).value == "Co3O4" and ws.cell(9, 3).value == 0.03
    assert ws.cell(10, 1).value == "CoO" and ws.cell(10, 2).value == 0.30
    assert ws.cell(11, 1).value == "lmfit 精修 · 精修旧峰归一权重"
    assert ws.cell(12, 1).value == "Co metal" and ws.cell(12, 2).value == pytest.approx(
        float(refined.fractions[0]))
    assert ws.cell(13, 1).value == "Co3O4" and ws.cell(14, 1).value == "CoO"
    assert ws.cell(15, 1).value == "拟合漂移 (eV)" and ws.cell(15, 2).value == pytest.approx(
        round(refined.shift_eV, 3))
    assert ws.cell(16, 1).value == "R²" and ws.cell(16, 2).value == pytest.approx(
        round(refined.r_squared, 4))
    data_ws = wb[[s for s in wb.sheetnames if s.startswith("Co2p")][0]]
    assert data_ws.max_row >= 701
    assert data_ws.cell(1, 3).value == "Model"
    assert data_ws.cell(2, 1).value == pytest.approx(float(region.be[0]))
    assert data_ws.cell(2, 2).value == pytest.approx(float(region.counts[0]))
    expected_model = float(np.interp(region.be[0], refined.grid,
        np.asarray(refined.model_curve) * float(region.counts.max())))
    assert data_ws.cell(2, 3).value == pytest.approx(expected_model, rel=1e-4)
    assert data_ws.cell(3, 3).value is not None


def test_export_report_without_analysis(tmp_path):
    out = tmp_path / "raw.xlsx"
    call(export_report, out, _region(), None, None)
    wb = openpyxl.load_workbook(out)
    assert "Summary" in wb.sheetnames  # 仅元数据
    assert any(s.startswith("Co2p") for s in wb.sheetnames)


def test_export_report_bad_extension(tmp_path):
    raises(ValueError, export_report, tmp_path / "r.csv", _region(), None, None, match="xlsx")


def test_export_refined_on_coarser_grid(tmp_path):
    """回归：区域点数多于精修网格（829 vs 701）时数据表 Model 列按插值写满。"""
    from types import SimpleNamespace

    import openpyxl

    from autoxps.core.importers import sniff_and_import
    from autoxps.report.xlsx import export_report

    region = call(next,(
        r for r in call(sniff_and_import, DATA / "CoOx.json") if r.name.startswith("Co2p")
    ))
    refined = SimpleNamespace(
        phases=["A", "B"], fractions=[0.5, 0.5], shift_eV=0.0, sigma_eV=0.3,
        r_squared=0.99, grid=np.linspace(770, 840, 701),
        model_curve=np.ones(701), phase_curves=[],
    )
    out = tmp_path / "r.xlsx"
    call(export_report, out, region, None, refined)
    wb = openpyxl.load_workbook(out)
    ws = wb.worksheets[0]
    assert ws.max_row == region.n_points + 1  # 数据全部写满，另有一行表头
    actual = np.array(list(ws.iter_rows(min_row=2, max_col=3, values_only=True)), dtype=float)
    np.testing.assert_allclose(actual[:, 0], region.be)
    np.testing.assert_allclose(actual[:, 1], region.counts)
    expected = np.interp(region.be, refined.grid, refined.model_curve * region.counts.max())
    np.testing.assert_allclose(actual[:, 2], expected)
    assert ws.cell(row=region.n_points + 1, column=3).value == pytest.approx(expected[-1])
    wb.close()


def test_integrated_report_sheets_and_overview(tmp_path):
    """整合报告：总览 + 多区域数据页（重名唯一化）+ 元素归属页。"""
    import openpyxl

    from autoxps.core.model import XPSRegion
    from autoxps.report.xlsx import export_integrated_report

    be = np.linspace(775, 815, 50)
    def mk(name):
        return call(XPSRegion, name=name, be=be, counts=np.exp(-((be - 780) / 2) ** 2) * 100)

    from types import SimpleNamespace

    result = {
        "phases": ["Co metal", "CoO"],
        "fractions": np.array([0.4, 0.6]),
        "std": np.array([0.02, 0.03]),
        "refined": None,
    }
    refined = SimpleNamespace(
        phases=["Co metal", "CoO"], fractions=[0.41, 0.59],
        shift_eV=0.123, r_squared=0.9876, grid=be, model_curve=np.exp(-((be - 780) / 2) ** 2))
    result_refined = dict(result, refined=refined)
    out = call(export_integrated_report,
        tmp_path / "集成.xlsx",
        [(mk("重复名"), result_refined), (mk("重复名"), result), (mk("Co2p"), result)],
        identify_rows=[("C1s", "C", "284.9", "金刚石碳(Carbon)", "0.3", "高可信")],
    )
    wb = openpyxl.load_workbook(out)
    assert wb.sheetnames[0] == "总览"
    assert "重复名" in wb.sheetnames and "重复名~2" in wb.sheetnames and "Co2p" in wb.sheetnames
    assert "元素归属" in wb.sheetnames
    ov = wb["总览"]
    assert ov.cell(4, 2).value == 3  # 已分析区域数（行 4 = 0 基 3）
    assert ov.cell(7, 1).value == "重复名" and ov.cell(11, 1).value == "Co2p"
    # 总览头部（标题/时间标签/作者/区域数）
    assert ov.cell(1, 1).value == "AutoXPS 整合分析报告"
    assert ov.cell(2, 1).value == "生成时间" and ov.cell(2, 2).value
    assert ov.cell(3, 1).value == "作者"
    assert ov.cell(3, 2).value == "苏州国家实验室-分析测试与仪器平台  刘嘉辉 / 胡云"
    assert ov.cell(4, 1).value == "已分析区域"
    # 总览分别列出 CNN 与精修分数，std 仅对应 CNN。
    heads = [ov.cell(6, c).value for c in range(1, 10)]
    assert heads == ["区域", "相", "CNN分数", "CNN采样标准差", "精修分数", "精修R²",
                     "拟合漂移(eV)", "数据源", "能量校准(eV)"]
    assert ov.cell(7, 2).value == "Co metal" and ov.cell(7, 3).value == 0.4
    assert ov.cell(8, 3).value == 0.6 and ov.cell(8, 2).value == "CoO"
    assert ov.cell(7, 5).value == 0.41 and ov.cell(8, 5).value == 0.59
    assert ov.cell(7, 4).value == 0.02 and ov.cell(8, 4).value == 0.03
    assert ov.cell(11, 2).value == "Co metal"  # 第三个区域行
    # 带 refined 的首区域：R²/漂移列数值
    assert ov.cell(7, 6).value == 0.9876 and ov.cell(7, 7).value == 0.123
    assert ov.cell(8, 6).value in (None, "") and ov.cell(8, 7).value in (None, "")
    # 数据页表头 + 首行数值
    dw = wb["Co2p"]
    assert dw.cell(1, 1).value == "Binding Energy (eV)" and dw.cell(1, 2).value == "Counts"
    first_energy = dw.cell(2, 1).value
    require(first_energy is not None, "数据页第 2 行第 1 列应是第一个结合能")
    assert abs(first_energy - 775.0) < 1e-6
    # 归属页全行
    idw = wb["元素归属"]
    assert [idw.cell(1, c).value for c in range(1, 7)] == [
        "区域", "元素", "实测BE(eV)", "最可能化学态", "z(RMS)", "判定"]
    assert [idw.cell(2, c).value for c in range(1, 7)] == [
        "C1s", "C", "284.9", "金刚石碳(Carbon)", "0.3", "高可信"]


def test_integrated_report_requires_results(tmp_path):
    from autoxps.report.xlsx import export_integrated_report

    raises(ValueError, export_integrated_report, tmp_path / "空.xlsx", [], match="没有可导出")
