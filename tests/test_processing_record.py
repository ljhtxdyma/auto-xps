"""变换链记录：记下分析实际使用的网格、窗口和设置，随会话保存；旧结果不补造。"""
import json
from contextlib import closing
from operator import getitem, setitem
from pathlib import Path

import numpy as np
import openpyxl
import pytest

from autoxps.core.fit_diagnostics import BOUND_PARAMETERS, FitDiagnostics, ParameterBoundHit
from autoxps.core.importers import sniff_and_import
from autoxps.core.model import XPSRegion
from autoxps.core.processing import processing_notes, processing_record
from autoxps.core.results import analysis_notes
from autoxps.core.session import read_workspace, save_workspace
from autoxps.fit.refine import RefineResult, _build_params, refine
from autoxps.knowledge.library import ReferenceLibrary
from autoxps.report.xlsx import export_integrated_report, export_report
from contracts import call, raises, require

REFERENCES = Path(__file__).parents[1] / "data" / "references"
GRID = np.arange(780., 790. + 1e-9, 0.5)  # 21 个网格点，780–790 eV
MEASURED = np.arange(781., 789. + 1e-9, 1.)  # 9 个实测点，全在网格上；窗口内有 17 个网格点
PARSER = {"importer": "两列文本", "hv": 1486.6, "counts_unit": "counts", "group": None}
CNN_TEXT = (
    "变换链：两列文本 解析（光源能量 (eV) 1486.6；强度单位 counts；分组 None）"
    " → 实测 781.00–789.00 eV（9 点）线性插值到模型网格 780.00–790.00 eV"
    "（步长 0.5 eV，21 点，实测范围之外填 0） → 按重采样峰高 9 归一 → CNN 取 20 次 MC-Dropout 采样的均值"
)
REFINED_TEXT = (
    " → 精修以 CNN 分数为初值，只在落在实测窗口内的 17 个网格点上拟合"
    "（整体漂移 ±3 eV；附加展宽 FWHM 0–2 eV，幅度 0.2–2，常数背景 0–0.4，"
    "线性背景 -0.1–0.1；峰高归一单位）"
)
CHAIN = CNN_TEXT + REFINED_TEXT + "。"
UNRECORDED = "未记录变换链；重新分析可生成。"


def region(**meta):
    return call(XPSRegion, "Co2p", MEASURED, np.arange(1., 10.), meta)


def refined(phases=("A",), diagnostics=None, **overrides):
    values = dict(phases=list(phases), fractions=np.full(len(phases), 1. / len(phases)), shift_eV=0.,
                  sigma_eV=0., r_squared=1., grid=GRID, model_curve=np.zeros(21),
                  normalization_peak=9., diagnostics=diagnostics)
    return call(RefineResult, **dict(values, **overrides))


def diagnostics():
    hit = call(ParameterBoundHit, "sigma_eV", "lower", 0., 0., 2., .0002)
    return call(FitDiagnostics, 17, .01, None, None, bound_hits=(hit,))


def analysis(record, fitted):
    result = {"phases": ["A"], "fractions": np.array([1.]), "std": np.array([.01]),
              "grid": GRID, "spectrum": np.zeros(21), "refined": fitted}
    if record is not None:
        result["processing"] = record
    return result


def saved_result(payload):
    return call(getitem, call(getitem, call(getitem, payload, "analyses"), 0), "result")


def loaded_result(path):
    loaded = call(read_workspace, path)
    return call(getitem, call(getitem, loaded, "analyses"), id(call(getitem, call(getitem, loaded, "regions"), 0)))


def resave(path, loaded):
    call(save_workspace, path, call(getitem, loaded, "regions"), call(getitem, loaded, "analyses"), [],
         call(getitem, loaded, "state"))


# ---------- 记录的内容 ----------

def test_record_states_the_grid_window_and_settings_actually_used():
    measured = region(source_path="E:/x.csv", source_sha256="ab" * 32, source_bytes=12, sample_id="sample:s",
                      traces=[{"k": 1}], **PARSER)
    record = call(processing_record, measured, GRID)
    assert record == {
        "version": 1, "parser": PARSER,
        "grid": {"start_eV": 780., "stop_eV": 790., "points": 21, "step_eV": 0.5},
        "measured": {"start_eV": 781., "stop_eV": 789., "points": 9},
        "overlap_points": 17, "normalisation_peak": 9., "mc_samples": 20, "refine": None,
    }


def test_default_refinement_settings_match_the_bounds_the_refinement_uses():
    record = call(processing_record, region(), GRID, refined=refined(phases=("A", "B", "C")))
    settings = call(getitem, record, "refine")
    assert settings == {"max_shift_eV": 3.0, "initial": "cnn", "bounds": {
        "shift_eV": [-3.0, 3.0], "sigma_eV": [0., 2.], "amplitude": [0.2, 2.],
        "bg0": [0., 0.4], "bg1": [-0.1, 0.1]}}
    params = call(_build_params, 3, None, 3.0)
    assert settings["bounds"] == {name: [params[name].min, params[name].max] for name in BOUND_PARAMETERS}


def test_explicit_settings_are_recorded_as_given():
    record = call(processing_record, region(), GRID, refined=refined(), mc_samples=5, max_shift=1.5,
                  initial="uniform")
    assert record["mc_samples"] == 5
    assert record["refine"] == {"max_shift_eV": 1.5, "initial": "uniform", "bounds": {
        "shift_eV": [-1.5, 1.5], "sigma_eV": [0., 2.], "amplitude": [0.2, 2.],
        "bg0": [0., 0.4], "bg1": [-0.1, 0.1]}}


def test_record_agrees_with_a_real_refinement_of_the_same_region():
    library = call(ReferenceLibrary.load, REFERENCES)
    grid = library.grid
    spectrum = np.exp(-((grid - grid[50]) / 1.2) ** 2) * 300 + 20
    measured = call(XPSRegion, "g", grid[80:621], spectrum[80:621])
    fitted = call(refine, measured, library, init_fractions=np.array([.3, .4, .3]))
    assert fitted is not None  # 精修放弃时返回 None；先断言拿到了结果，再取属性
    record = call(processing_record, measured, grid, refined=fitted)
    assert call(getitem, record, "normalisation_peak") == fitted.normalization_peak
    assert record["overlap_points"] == fitted.diagnostics.n_points == 541
    assert record["measured"] == {"start_eV": grid[80], "stop_eV": grid[620], "points": 541}


# ---------- 说明文字 ----------

def test_notes_render_the_recorded_chain():
    record = call(processing_record, region(**PARSER), GRID, refined=refined())
    assert call(processing_notes, {"processing": record}) == CHAIN
    cnn_only = call(processing_record, region(**PARSER), GRID)
    assert call(processing_notes, {"processing": cnn_only}) == CNN_TEXT + "。"


def test_unknown_parser_options_keep_their_own_names():
    record = call(processing_record, region(importer="X", custom_flag=True), GRID)
    assert call(processing_notes, {"processing": record}).startswith("变换链：X 解析（custom_flag True） → 实测")
    bare = dict(record, parser={})
    assert call(processing_notes, {"processing": bare}).startswith("变换链：解析器未记录 → 实测")


def test_results_without_a_record_say_so_and_do_not_invent_one():
    bare = {"phases": ["A"], "fractions": np.array([1.]), "std": np.array([.01])}
    assert call(processing_notes, bare) == UNRECORDED
    assert call(analysis_notes, bare).splitlines()[-1] == UNRECORDED
    assert CHAIN in call(analysis_notes, analysis(call(processing_record, region(**PARSER), GRID, refined=refined()),
                                                 refined()))


def test_worker_result_carries_the_record_of_what_it_did():
    from PySide6.QtWidgets import QApplication

    from autoxps.gui.workers import AnalysisWorker
    from autoxps.ml.models import RegressionCNN
    from autoxps.ml.predict import PhasePredictor

    QApplication.instance() or QApplication([])  # 信号需要 Qt 应用对象
    library = call(ReferenceLibrary.load, REFERENCES)
    grid = library.grid
    predictor = call(PhasePredictor, call(RegressionCNN, len(grid), 3), library.phase_names, grid, library=library)
    measured = call(XPSRegion, "g", grid[100:601], np.exp(-((grid[100:601] - grid[300]) / 1.2) ** 2) * 300 + 20)
    worker = call(AnalysisWorker, predictor, measured)
    got, failures = [], []
    worker.finished_ok.connect(got.append)
    worker.failed.connect(failures.append)
    call(worker.run)  # 同步执行：这里查结果内容；线程生命周期另有用例
    assert len(got) == 1 and failures == []
    result = call(getitem, got, 0)
    record = call(getitem, result, "processing")
    assert record == call(processing_record, measured, grid, refined=call(getitem, result, "refined"))
    assert record["mc_samples"] == 20
    assert call(getitem, result, "refined") is not None  # 下面的精修设置只在精修成功时有意义
    assert call(getitem, record, "refine") == {
        "max_shift_eV": 3.0, "initial": "cnn", "bounds": {
            "shift_eV": [-3.0, 3.0], "sigma_eV": [0., 2.], "amplitude": [0.2, 2.],
            "bg0": [0., 0.4], "bg1": [-0.1, 0.1]}}


def test_worker_delivers_the_result_when_the_record_cannot_be_made(monkeypatch):
    """记录失败不丢分析结果：结果照常交付、不带记录，进度栏说明原因。"""
    from PySide6.QtWidgets import QApplication

    from autoxps.gui import workers
    from autoxps.ml.models import RegressionCNN
    from autoxps.ml.predict import PhasePredictor

    QApplication.instance() or QApplication([])
    grid = np.linspace(770., 840., 701)
    predictor = call(PhasePredictor, call(RegressionCNN, len(grid), 3), ["A", "B", "C"], grid)
    measured = call(XPSRegion, "g", grid[100:601], np.exp(-((grid[100:601] - grid[300]) / 1.2) ** 2) * 300 + 20)
    worker = call(workers.AnalysisWorker, predictor, measured)
    got, failures, messages = [], [], []
    worker.finished_ok.connect(got.append)
    worker.failed.connect(failures.append)
    worker.progress.connect(messages.append)

    def cannot_record(*args, **kwargs):
        raise RuntimeError("grid cannot be used for resampling")

    monkeypatch.setattr(workers, "processing_record", cannot_record)
    call(worker.run)
    assert len(got) == 1 and failures == []
    result = call(getitem, got, 0)
    assert "processing" not in result  # 没有记录就不附上：保存会话时不会被当成一份记录去校验
    assert call(processing_notes, result) == UNRECORDED
    assert any("变换链未能记录" in message and "resampling" in message for message in messages)
    assert call(len, call(getitem, result, "fractions")) == 3  # CNN 结果与精修结果原样交付


# ---------- 解析器名称 ----------

def test_import_records_which_parser_read_the_file(tmp_path):
    text = tmp_path / "a.csv"
    text.write_text("284.5,10\n285.0,30\n285.5,20\n", encoding="utf-8")
    project = tmp_path / "b.json"
    project.write_text(json.dumps({"Core levels": {"C1s": {"B.E.": [3., 2., 1.], "Raw Data": [10., 30., 20.]}},
                                   "SampleNames": {"C1s": "s"}}), encoding="utf-8")
    for path, name in ((text, "两列文本"), (project, "KherveFitting 工程")):
        imported = call(sniff_and_import, path)
        record = call(processing_record, call(getitem, imported, 0), GRID)
        assert call(getitem, call(getitem, record, "parser"), "importer") == name


# ---------- 会话 ----------

@pytest.fixture
def chain_session(tmp_path):
    measured = region(**PARSER)
    fitted = refined(diagnostics=diagnostics())
    result = analysis(call(processing_record, measured, GRID, refined=fitted), fitted)
    path = tmp_path / "chain.json"
    call(save_workspace, path, [measured], {id(measured): result}, [], {})
    return path, json.loads(path.read_text(encoding="utf-8"))


def test_record_roundtrips_and_resaves_identically(chain_session):
    path, payload = chain_session
    record = call(getitem, loaded_result(path), "processing")
    assert record == call(getitem, saved_result(payload), "processing")
    resave(path, call(read_workspace, path))
    again = json.loads(path.read_text(encoding="utf-8"))
    assert again["analyses"] == payload["analyses"] and again["regions"] == payload["regions"]


def test_historical_results_do_not_gain_a_record(chain_session):
    path, payload = chain_session
    call(dict.pop, saved_result(payload), "processing")
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert "processing" not in loaded_result(path)
    resave(path, call(read_workspace, path))
    assert "processing" not in saved_result(json.loads(path.read_text(encoding="utf-8")))


@pytest.mark.parametrize("drop_refined", [False, True])
def test_record_without_cnn_grid_or_without_refinement_is_still_consistent(chain_session, drop_refined):
    path, payload = chain_session
    result = saved_result(payload)
    call(dict.pop, result, "grid")
    call(dict.pop, result, "spectrum")
    if drop_refined:
        call(setitem, result, "refined", None)
        call(setitem, call(getitem, result, "processing"), "refine", None)
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert call(getitem, loaded_result(path), "processing") == call(getitem, result, "processing")


def test_smallest_valid_windows_are_accepted(tmp_path):
    """三点网格上只有一个网格点落进窗口、只采样一次、两点网格：都是合法记录的下限。"""
    measured = call(XPSRegion, "tiny", [780.2, 780.8], [3., 5.])
    grid = np.array([780., 780.5, 781.])
    record = call(processing_record, measured, grid, mc_samples=1)
    require(record["overlap_points"] == 1 and record["grid"]["points"] == 3, "窗口内应只有一个网格点")
    two_points = call(XPSRegion, "pair", grid[:2], [4., 6.])
    assert call(processing_record, two_points, grid[:2])["grid"]["points"] == 2
    path = tmp_path / "tiny.json"
    result = {"phases": ["A"], "fractions": np.array([1.]), "std": np.array([.01]), "processing": record}
    call(save_workspace, path, [measured], {id(measured): result}, [], {})
    assert call(getitem, loaded_result(path), "processing") == record


def test_fractional_peak_and_sub_eV_shift_limit_are_accepted(tmp_path):
    """计数率数据的峰高可以小于 1，漂移范围也可以小于 1 eV：都按原值记录并读回。"""
    measured = call(XPSRegion, "rate", MEASURED, 0.1 * np.exp(-((MEASURED - 785.) / 2.) ** 2) + 0.01)
    fitted = refined(diagnostics=diagnostics())
    record = call(processing_record, measured, GRID, refined=fitted, max_shift=0.5)
    require(0. < record["normalisation_peak"] < 1., "峰高应小于 1")
    require(record["refine"]["max_shift_eV"] == 0.5, "漂移范围应按给定的 0.5 eV 记录")
    assert record["refine"]["bounds"]["shift_eV"] == [-0.5, 0.5]
    path = tmp_path / "rate.json"
    call(save_workspace, path, [measured], {id(measured): analysis(record, fitted)}, [], {})
    assert call(getitem, loaded_result(path), "processing") == record


@pytest.mark.parametrize("field,value", [
    ("version", 2), ("version", True), ("version", 1.),
    ("parser", ["a"]), ("parser", {"importer": "VAMAS", "traces": [1]}), ("parser", {"hv": float("nan")}),
    ("grid", {"start_eV": 780., "stop_eV": 790., "step_eV": 0.5, "points": 20}),
    ("grid", {"start_eV": 780.5, "stop_eV": 790., "step_eV": 0.5, "points": 21}),
    ("grid", {"start_eV": 780., "stop_eV": 789.5, "step_eV": 0.5, "points": 21}),
    ("grid", {"start_eV": 780., "stop_eV": 790., "step_eV": -0.5, "points": 21}),
    ("grid", {"start_eV": 780., "stop_eV": 790., "step_eV": 0.5, "points": 2.}),
    ("grid", {"start_eV": 780., "stop_eV": 790., "step_eV": 0.5, "points": 21.}),  # 数值对、类型不对
    ("measured", {"start_eV": 781.5, "stop_eV": 789., "points": 9}),
    ("measured", {"start_eV": 781., "stop_eV": 789., "points": 10}),
    ("measured", {"start_eV": 789., "stop_eV": 781., "points": 9}),
    ("measured", {"start_eV": 781., "stop_eV": 789., "points": 9.}),
    ("overlap_points", 16), ("overlap_points", 0), ("overlap_points", True), ("overlap_points", 17.),
    ("normalisation_peak", 0.), ("normalisation_peak", -1.), ("normalisation_peak", True),
    ("mc_samples", 0), ("mc_samples", 2.), ("mc_samples", True),
])
def test_inconsistent_record_fields_rejected(chain_session, field, value):
    path, payload = chain_session
    call(setitem, call(getitem, saved_result(payload), "processing"), field, value)
    path.write_text(json.dumps(payload), encoding="utf-8")
    raises(ValueError, read_workspace, path)


@pytest.mark.parametrize("corruption", ["extra", "missing"])
def test_record_schema_is_strict(chain_session, corruption):
    path, payload = chain_session
    record = call(getitem, saved_result(payload), "processing")
    if corruption == "extra":
        call(setitem, record, "operator", "someone")
    else:
        call(dict.pop, record, "parser")
    path.write_text(json.dumps(payload), encoding="utf-8")
    raises(ValueError, read_workspace, path)


@pytest.mark.parametrize("field,value", [
    ("max_shift_eV", 0.), ("max_shift_eV", -1.), ("initial", ""), ("initial", 5), ("initial", True),
    ("bounds", ["shift_eV", "sigma_eV", "amplitude", "bg0", "bg1"]),
    ("bounds", {"shift_eV": [-3., 3.], "sigma_eV": [0., 2.], "amplitude": [0.2, 2.], "bg0": [0., 0.4]}),
    ("bounds", {"shift_eV": [-3., 3.], "sigma_eV": [0., 2.], "amplitude": [0.2, 2.], "bg0": [0., 0.4],
                "bg1": [-0.1, 0.1], "f0": [0., 1.]}),
    ("bounds", {"shift_eV": [3., -3.], "sigma_eV": [0., 2.], "amplitude": [0.2, 2.], "bg0": [0., 0.4],
                "bg1": [-0.1, 0.1]}),
    ("bounds", {"shift_eV": [-3., 2.], "sigma_eV": [0., 2.], "amplitude": [0.2, 2.], "bg0": [0., 0.4],
                "bg1": [-0.1, 0.1]}),
    ("bounds", {"shift_eV": [-3., 3.], "sigma_eV": [0.5, 2.], "amplitude": [0.2, 2.], "bg0": [0., 0.4],
                "bg1": [-0.1, 0.1]}),
])
def test_inconsistent_refinement_settings_rejected(chain_session, field, value):
    path, payload = chain_session
    call(setitem, call(getitem, call(getitem, saved_result(payload), "processing"), "refine"), field, value)
    path.write_text(json.dumps(payload), encoding="utf-8")
    raises(ValueError, read_workspace, path)


@pytest.mark.parametrize("change", ["refine_only", "result_only", "points", "bound_hit"])
def test_record_must_agree_with_the_saved_result(chain_session, change):
    path, payload = chain_session
    result = saved_result(payload)
    if change == "refine_only":
        call(setitem, result, "refined", None)
    elif change == "result_only":
        call(setitem, call(getitem, result, "processing"), "refine", None)
    elif change == "points":
        call(setitem, call(getitem, call(getitem, result, "refined"), "diagnostics"), "n_points", 16)
    else:
        call(setitem, call(getitem, call(getitem, call(getitem, result, "refined"), "diagnostics"), "bound_hits"), 0,
             {"parameter": "amplitude", "side": "lower", "value": 0.5, "lower": 0.5, "upper": 2., "tolerance": .00015})
    path.write_text(json.dumps(payload), encoding="utf-8")
    raises(ValueError, read_workspace, path)


def test_record_must_match_the_region_it_was_recorded_for(tmp_path):
    measured = region(**PARSER)
    record = call(processing_record, measured, GRID)
    other = call(XPSRegion, "Co2p", MEASURED[:-1], np.arange(1., 9.))
    path = tmp_path / "other.json"
    raises(ValueError, save_workspace, path, [other], {id(other): analysis(record, None)}, [], {},
           match="实测窗口与区域不一致")
    assert not path.exists()


# ---------- 报告 ----------

def test_summary_sheet_and_diagnostics_carry_the_chain(tmp_path):
    measured = region(**PARSER)
    with_record = analysis(call(processing_record, measured, GRID, refined=refined()), refined())
    without = analysis(None, refined())
    single, integrated = tmp_path / "single.xlsx", tmp_path / "integrated.xlsx"
    call(export_report, single, measured, with_record, with_record["refined"])
    call(export_integrated_report, integrated, [(measured, without)])
    with closing(openpyxl.load_workbook(single)) as book:
        labels = [row[0] for row in book["Summary"].values]
        require("变换链" in labels, f"汇总页应有“变换链”一行，实际首列：{labels}")
        index = labels.index("变换链")
        assert book["Summary"].cell(index + 1, 2).value == CHAIN
        notes = call(getitem, call(getitem, list(book["诊断"].values), 1), 5)
        require(isinstance(notes, str), "单区域报告诊断页第 2 行第 6 列应是说明文字")
        assert notes.endswith(CHAIN)
    with closing(openpyxl.load_workbook(integrated)) as book:
        rows = list(book["诊断"].values)
        require(len(rows) == 2, "整合报告的诊断页应有一行区域数据")
        notes = call(getitem, call(getitem, rows, 1), 5)
        require(isinstance(notes, str), "整合报告诊断页第 2 行第 6 列应是说明文字")
        assert notes.endswith(UNRECORDED)
