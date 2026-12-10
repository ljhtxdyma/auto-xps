"""化学态识别引擎测试：真实赛默飞数据 + 合成谱。"""
from pathlib import Path
from operator import getitem

import numpy as np
import pytest

from autoxps.core.importers import sniff_and_import
from autoxps.core.model import XPSRegion
from autoxps.identify.engine import (
    calibration_shift,
    find_peaks,
    identify_all,
    identify_region,
)
from autoxps.knowledge.textbook import TextbookKB, parse_textbook
from contracts import call, require

DATA = Path(__file__).parent / "data"
EXPERIMENT = DATA / "thermo_identify"


@pytest.fixture(scope="module")
def kb():
    return call(TextbookKB.load)


@pytest.fixture
def regions():
    regions = call(sniff_and_import, EXPERIMENT)
    require(bool(regions), "真实赛默飞目录应导入出谱")  # 失败由 conftest 在调用阶段以断言报出
    return regions


def _first(items, wanted, key):
    """按键取第一项；取不到时用断言报出（next() 的 StopIteration 会被变异运行器当作基础设施错误）。"""
    hits = [item for item in items if key(item) == wanted]
    assert hits, f"应有 {wanted!r} 这一项"
    return hits[0]


def _gaussian_region(name, center, fwhm=1.0, lo=None, hi=None, n=301, amp=1000.0):
    lo = center - 10 if lo is None else lo
    hi = center + 10 if hi is None else hi
    be = np.linspace(lo, hi, n)
    counts = amp * np.exp(-4 * np.log(2) * (be - center) ** 2 / fwhm**2) + 10
    return call(XPSRegion, name=name, be=be, counts=counts)


def test_find_peaks_linear_background():
    region = _gaussian_region("T", 500.0, fwhm=2.0)
    peaks = call(find_peaks, region)
    assert len(peaks) == 1
    assert peaks[0][0] == pytest.approx(500.0, abs=0.2)


def test_calibration_shift_from_c1s():
    c1s = _gaussian_region("C1s", 285.3)  # 带 0.5 eV 荷电
    assert call(calibration_shift, [c1s]) == pytest.approx(-0.5, abs=0.15)


def test_c1s_identifies_adsorbed_carbon(kb):
    c1s = _gaussian_region("C1s", 284.8)
    report = call(identify_region, c1s, kb, [c1s])
    assert report is not None and report.best is not None
    # 284.8±0.3 处金刚石碳与吸附碳同位（教材如此），两者都应 z<0.5
    assert report.best.z_total < 0.5
    top2 = {a.state for a in report.assignments[:2]}
    assert "C-C/C-H(吸附碳)" in top2 or "C-C/C-H(有机材料)" in top2


def test_auger_parameter_resolves_cu_degeneracy(regions, kb):
    """Cu0/Cu+ 峰位简并由 α′ 区分；缺测的其他化合物仍保留并提示。"""
    cu2p = _first(regions, "P5·Cu2p", key=lambda r: r.name)
    report = call(identify_region, cu2p, kb, regions)
    assert report is not None
    require(report.best is not None, "Cu2p 应给出一个最可能的归属")
    assert report.be_measured == pytest.approx(933.0, abs=0.5)  # 932.6+0.4 校准
    oxide = _first(report.assignments, "Cu2O", key=lambda a: a.state)
    assert oxide.alpha_measured == pytest.approx(1849.2, abs=0.4)
    assert oxide.z_alpha < 1.0
    cu0 = _first(report.assignments, "Cu(0)", key=lambda a: a.state)
    assert cu0.z_alpha > 5.0  # α′ 明显不符 → 降级
    assert report.best.state == "CuInS2"
    assert report.best.z_total < oxide.z_total
    assert report.best.verdict.startswith("证据不足")


def test_p8_dominant_state_and_element_gaps(regions, kb):
    """P8 主态 Cu2O（α′ 判据）；未测 In/S/I 仅提示证据不足。

    注：CNN 检出的 7% CuO 低于单峰金律引擎的分辨极限（LMM 复合主峰仍在 Cu2O 位），
    属精修定量层的能力，教材层不重复声称。
    """
    p8 = _first(regions, "P8·Cu2p", key=lambda r: r.name)
    report = call(identify_region, p8, kb, regions)
    assert report is not None
    require(report.best is not None, "P8 Cu2p 应给出一个最可能的归属")
    assert report.best.state == "Cu2O"
    indium = [a for a in report.assignments if "In" in a.state]
    assert indium and all(not a.veto and a.evidence_gaps for a in indium)


def test_cross_check_veto_and_pass(kb):
    """金律：判 Li2O 必须同见 O1s@528.5——缺失否决，存在通过。"""
    li = _gaussian_region("Li1s", 55.6, lo=45, hi=65)
    o_right = _gaussian_region("O1s", 528.5, lo=520, hi=540)
    o_wrong = _gaussian_region("O1s", 532.0, lo=520, hi=540)
    report_pass = call(identify_region, li, kb, [li, o_right])
    report_veto = call(identify_region, li, kb, [li, o_wrong])
    assert report_pass is not None and report_veto is not None, "Li1s 应给出归属报告"
    passed = _first(report_pass.assignments, "Li_2O", key=lambda a: a.state)
    assert not passed.veto
    vetoed = _first(report_veto.assignments, "Li_2O", key=lambda a: a.state)
    assert vetoed.veto
    assert any("伴峰缺失" in r for r in vetoed.veto_reasons)


def test_identify_all_skips_auger_and_survey(regions, kb):
    reports = call(identify_all, regions, kb)
    names = [r.region for r in reports]
    assert not any("LM" in n.upper() for n in names)  # 俄歇区域只作辅助
    assert not any("Survey" in n for n in names)
    require(bool(reports), "真实数据应给出归属报告")
    zr = _first(reports, "Zr3d", key=lambda r: r.orbital)
    require(zr.best is not None, "Zr3d 应给出一个最可能的归属")
    assert zr.best.state == "ZrO_2"  # ZrO2 载体，高可信
    # C1s 校准按来源样本隔离，各位置不能借用别处的校准。
    from autoxps.core.context import effective_shift
    for report in reports:
        region = _first(regions, report.region, key=lambda r: r.name)
        assert report.shift_applied == pytest.approx(call(effective_shift, region, regions))


def test_assignment_verdict_tiers():
    """可信级分级与否决文案。"""
    from autoxps.identify.engine import Assignment

    a = call(Assignment, state="X", be_ref=100.0, z_be=0.5)
    assert a.verdict == "高可信" and a.z_total == pytest.approx(0.5)
    a2 = call(Assignment, state="X", be_ref=100.0, z_be=1.5)
    assert a2.verdict == "可信"
    a3 = call(Assignment, state="X", be_ref=100.0, z_be=2.5)
    assert a3.verdict == "存疑"
    a4 = call(Assignment, state="X", be_ref=100.0, z_be=5.0)
    assert a4.verdict == "不符"
    a5 = call(Assignment, state="X", be_ref=100.0, z_be=0.1, veto_reasons=["缺元素 In/S"])
    assert a5.verdict == "否决(缺元素 In/S)"
    # 均方根：两个判据分摊 sqrt((3²+4²)/2) = sqrt(12.5)
    a6 = call(Assignment, state="X", be_ref=100.0, z_be=3.0, z_alpha=4.0)
    assert a6.z_total == pytest.approx(12.5**0.5)


def test_calibration_shift_no_peak_and_flat():
    """无峰/平谱的 C1s 不产生位移。"""
    flat = call(XPSRegion, name="C1s", be=np.linspace(280, 290, 101), counts=np.full(101, 50.0))
    assert call(calibration_shift, [flat]) == 0.0
    assert call(calibration_shift, []) == 0.0


def test_num_cell_parsing():
    """数值单元格变体：空/短横线/范围/带噪声文本。"""
    from autoxps.knowledge.textbook import _num

    assert call(_num, "") == (None, None)
    assert call(_num, "-") == (None, None)
    assert call(_num, "932.63") == (932.63, None)
    assert call(_num, "2010.0~2010.1") == (pytest.approx(2010.05), pytest.approx(0.05))
    assert call(_num, "约 285 eV") == (285.0, None)


def test_engine_kill_batch_thresholds(kb):
    """引擎常数/分支杀灭批：地板 σ、判级边界、入围阈值、交叉峰容差。"""
    from autoxps.identify.engine import Assignment

    # 判级边界（3.5 eV 分界存疑/不符）
    assert call(Assignment, state="X", be_ref=1.0, z_be=3.4).verdict == "存疑"
    assert call(Assignment, state="X", be_ref=1.0, z_be=3.6).verdict == "不符"
    # 峰位地板 σ=0.2：CuI(σ=0.03) 偏 0.1 eV → z≈0.5
    cu = _gaussian_region("Cu2p", 932.60, fwhm=1.0, lo=925, hi=945)
    rep = call(identify_region, cu, kb, [cu])
    require(rep is not None, "Cu2p 应给出归属报告")
    cu_i = _first(rep.assignments, "CuI", key=lambda a: a.state)
    assert cu_i.z_be == pytest.approx(0.10 / 0.2, abs=0.3)
    # 入围阈值 z_be≤3：3.4σ 在、3.7σ 出
    c_in = _gaussian_region("C1s", 284.8 + 2.8 * 0.3)
    rep_in = call(identify_region, c_in, kb, [c_in])
    require(rep_in is not None, "C1s 应给出归属报告")
    names_in = {a.state for a in rep_in.assignments}
    assert "C-C/C-H(吸附碳)" in names_in
    c_out = _gaussian_region("C1s", 284.8 + 3.6 * 0.3)
    rep_out = call(identify_region, c_out, kb, [c_out])
    require(rep_out is not None, "偏离参考位置的 C1s 也应给出归属报告")
    names_out = {a.state for a in rep_out.assignments}
    assert "C-C/C-H(吸附碳)" not in names_out
    # 交叉峰容差 3σ：3.2σ 外 → 缺失否决；2.8σ 内 → 通过
    li = _gaussian_region("Li1s", 55.6, lo=45, hi=65)
    far = _gaussian_region("O1s", 528.5 + 3.2 * 0.5, lo=520, hi=540)
    near = _gaussian_region("O1s", 528.5 + 2.8 * 0.5, lo=520, hi=540)
    rep_far = call(identify_region, li, kb, [li, far])
    require(rep_far is not None, "Li1s 应给出归属报告")
    far_reasons = _first(rep_far.assignments, "Li_2O", key=lambda a: a.state).veto_reasons
    assert any("伴峰缺失" in r for r in far_reasons)
    rep_near = call(identify_region, li, kb, [li, near])
    require(rep_near is not None, "Li1s 应给出归属报告")
    assert not _first(rep_near.assignments, "Li_2O", key=lambda a: a.state).veto


def test_engine_kill_batch_peak_detection():
    """峰检测常数杀灭批：5 点下限/零谱、索引 2 起点、去重距离与保留逻辑。"""
    def _peaks(counts):
        be = np.linspace(100, 100 + len(counts) - 1, len(counts))
        return [round(call(getitem, peak, 0), 2) for peak in call(find_peaks,
            call(XPSRegion, name="T", be=be, counts=np.asarray(counts, float)))]

    assert _peaks([1, 50, 60, 50, 1]) == [102.0]  # 恰 5 点可检
    assert _peaks([5, 5.5, 6, 5.5, 5]) == [102.0]  # 净峰 1.0 > 0
    assert _peaks([10, 10, 10, 10, 10]) == []  # 线性背景后全零
    assert _peaks([0, 5, 100, 5, 0, 0, 0, 0, 0, 0]) == [102.0]  # 峰在索引 2
    assert _peaks([0, 100, 0, 0, 0, 0, 90, 0, 0, 0, 0, 0]) == [102.0, 107.0]  # 远双峰都保留
    # 局部极大窗口 ±3：距离 4 的等强峰不应吞掉彼此
    assert _peaks([0, 120, 0, 0, 0, 100, 0, 0, 0, 0, 0]) == [103.0, 107.0]


def test_net_counts_shift_and_linear_background():
    """净谱：位移应用 + 端点线性背景完全扣除线性谱。"""
    from autoxps.identify.engine import net_counts

    be = np.linspace(100, 110, 21)
    counts = 2 * (be - 100) + 5  # 纯线性
    region = call(XPSRegion, name="T", be=be, counts=counts)
    packed = call(net_counts, region, shift=2.0)
    out_be, net = call(getitem, packed, 0), call(getitem, packed, 1)
    assert out_be[0] == pytest.approx(102.0)
    assert np.allclose(net, 0.0, atol=1e-9)
    packed = call(net_counts, region)
    be0, _ = call(getitem, packed, 0), call(getitem, packed, 1)
    assert be0[0] == pytest.approx(100.0)  # 默认位移 0


def test_calibration_ignores_distant_weak_peak():
    """校准只看强峰：低 BE 侧的弱峰（0.3×）不得拉动校准。"""
    be = np.linspace(280, 296, 321)
    counts = (
        800 * np.exp(-4 * np.log(2) * (be - 284.8) ** 2 / 1.2**2)
        + 240 * np.exp(-4 * np.log(2) * (be - 282.0) ** 2 / 1.2**2)
        + 8
    )
    region = call(XPSRegion, name="C1s", be=be, counts=counts)
    assert call(calibration_shift, [region]) == pytest.approx(0.0, abs=0.15)


def test_auger_pair_without_prefix_uses_default_hv(kb):
    """无位置前缀数据对 + 无 hv 元数据 → 默认 1486.6 计算 α′。"""
    cu2p = _gaussian_region("Cu2p", 932.60, lo=925, hi=945)
    lmm = _gaussian_region("CuLM2", 570.0, lo=560, hi=580)  # KE=1486.6-570=916.6
    rep = call(identify_region, cu2p, kb, [cu2p, lmm])
    require(rep is not None, "Cu2p 应给出归属报告")
    cu2o = _first(rep.assignments, "Cu2O", key=lambda a: a.state)
    assert cu2o.alpha_measured is not None
    assert cu2o.alpha_measured == pytest.approx(932.60 + 916.60, abs=0.4)
    assert cu2o.z_alpha is not None


def test_auger_z_scores_exact_values(regions, kb):
    """俄歇判据 z 精确值（地板 0.3）：P5 真实 Cu2p/CuLM2。"""
    cu2p = _first(regions, "P5·Cu2p", key=lambda r: r.name)
    rep = call(identify_region, cu2p, kb, regions)
    require(rep is not None, "P5 Cu2p 应给出归属报告")
    cu2o = _first(rep.assignments, "Cu2O", key=lambda a: a.state)
    assert cu2o.z_auger == pytest.approx(abs(916.68 - 916.40) / 0.3, abs=0.4)
    assert cu2o.z_alpha == pytest.approx(abs(1849.30 - 1849.17) / 0.32, abs=0.3)


def test_match_orbital_multi_table_element(kb):
    """多表元素（P2p/P2s）：区域名精确路由到对应轨道表。"""
    p2s = _gaussian_region("P2s", 190.7, lo=185, hi=196)
    rep = call(identify_region, p2s, kb, [p2s])
    require(rep is not None, "P2s 应给出归属报告")
    assert rep.orbital == "P2s"
    assert rep.best is not None and "PO" in rep.best.state


def test_report_names_the_orbital_of_the_table_header_when_the_title_names_only_the_element(tmp_path):
    """知识库里的化学态表标题只写元素名、表头写着轨道时（本机知识库的 Ge3d 表曾因此被归到 Ge2p）：
    Ge 3d 谱的归属报告标 Ge3d，Ge 的谱也算“同样本已测芯能级”的峰支持。"""
    from autoxps.identify import engine

    path = tmp_path / "book.md"
    path.write_text(
        "## 锗 Ge\n### 基本信息\n| 元素谱峰 | Ge2p、Ge3d、Ge3p |\n"
        "### 表 1 Ge（合成数据）\n| 化学态 | Ge3d_5/2 结合能/eV | 标准偏差/±eV |\n| --- | --- | --- |\n"
        "| 甲 | 30.0 | 0.3 |\n| 乙 | 31.5 | 0.3 |\n",
        encoding="utf-8",
    )
    book = call(TextbookKB, call(parse_textbook, path))
    ge3d = _gaussian_region("Ge 3d", 30.0, lo=25, hi=36)
    report = call(identify_region, ge3d, book, [ge3d])
    require(report is not None, "Ge 3d 谱应给出归属报告")
    assert report.orbital == "Ge3d"
    require(report.best is not None, "30.0 eV 的峰应对上化学态甲")
    assert report.best.state == "甲"
    assert call(engine._has_reference_peak, ge3d, call(getitem, book.elements, "Ge"), 0.0) is True


def test_region_whose_orbital_has_no_table_keeps_its_own_orbital_in_the_report(tmp_path):
    """知识库只有 Ge 3d 的表时，Ge 2p 谱的归属报告标 Ge2p——谱自己的轨道——不借第一张表的轨道名，也没有候选。
    区域名里认不出轨道的谱仍退回第一张表（既有行为，test_identify_boundaries.py 另有用例）。"""
    from autoxps.identify import engine

    path = tmp_path / "book.md"
    path.write_text(
        "## 锗 Ge\n### 基本信息\n| 元素谱峰 | Ge2p、Ge3d、Ge3p |\n"
        "### 表 1 Ge（合成数据）\n| 化学态 | Ge3d_5/2 结合能/eV | 标准偏差/±eV |\n| --- | --- | --- |\n"
        "| 甲 | 30.0 | 0.3 |\n| 乙 | 31.5 | 0.3 |\n",
        encoding="utf-8",
    )
    book = call(TextbookKB, call(parse_textbook, path))
    ge2p = _gaussian_region("Ge 2p", 1217.0, lo=1210, hi=1225)
    report = call(identify_region, ge2p, book, [ge2p])
    require(report is not None, "Ge 2p 谱应给出归属报告")
    assert report.orbital == "Ge2p"
    assert report.assignments == []
    assert call(engine._has_reference_peak, ge2p, call(getitem, book.elements, "Ge"), 0.0) is False
    odd = _gaussian_region("Ge 9z", 1217.0, lo=1210, hi=1225)
    unnamed = call(identify_region, odd, book, [odd])
    require(unnamed is not None, "认不出轨道的 Ge 谱也应给出归属报告")
    assert unnamed.orbital == "Ge3d"


def test_region_of_an_element_whose_only_table_is_not_tied_to_an_orbital_still_gets_its_candidates(tmp_path):
    """元素没有“元素谱峰”一行时，它的化学态表记在 main 下；这个元素的谱仍按这张表给出候选，轨道名沿用 main。"""
    path = tmp_path / "book.md"
    path.write_text("## 氪 Kr\n### 化学态\n| 化学态 | 结合能/eV |\n| --- | --- |\n| 甲 | 100.0 |\n", encoding="utf-8")
    book = call(TextbookKB, call(parse_textbook, path))
    kr = _gaussian_region("Kr 3d", 100.0, lo=95, hi=105)
    report = call(identify_region, kr, book, [kr])
    require(report is not None and report.best is not None, "Kr 3d 谱应按 main 下的那张表给出候选")
    assert report.orbital == "main"
    assert report.best.state == "甲"


def test_engine_kill_batch_round3(kb):
    """杀灭批第三轮：入围阈值余量、俄歇 σ 回退地板、峰距/窗宽、无峰守卫、前缀回退。"""
    from types import SimpleNamespace

    from autoxps.identify.engine import _apply_auger_scores, _ScoreContext

    # 入围阈值：z≈1.5 稳进；z≈3.3 稳出（3.0 边界两侧且远离 4.0）
    c_in = _gaussian_region("C1s", 284.8 + 1.5 * 0.3)
    rep_in = call(identify_region, c_in, kb, [c_in])
    require(rep_in is not None, "C1s 应给出归属报告")
    names_in = {a.state for a in rep_in.assignments}
    assert "C-C/C-H(吸附碳)" in names_in
    c_out = _gaussian_region("C1s", 284.8 + 3.1 * 0.3)
    rep_out = call(identify_region, c_out, kb, [c_out])
    require(rep_out is not None, "偏离参考位置的 C1s 也应给出归属报告")
    names_out = {a.state for a in rep_out.assignments}
    assert "C-C/C-H(吸附碳)" not in names_out

    # 俄歇 σ 缺失时的回退地板 0.3（直接单元：合成状态）
    ctx = call(_ScoreContext, be_measured=932.6, ke_peak=916.6, presence={"Cu"}, all_regions=[], shift=0.0)
    st = SimpleNamespace(name="X", be=932.6, be_sigma=0.2, cross_checks=[],
                         auger_ke=916.4, auger_sigma=None,
                         auger_param=1848.8, param_sigma=None)
    a = type("A", (), {})()
    from autoxps.identify.engine import Assignment

    a = call(Assignment, state="X", be_ref=932.6, z_be=0.0)
    call(_apply_auger_scores, st, a, ctx)
    assert a.z_auger == pytest.approx(0.2 / 0.3, rel=0.05)
    assert a.z_alpha == pytest.approx(0.4 / 0.3, rel=0.05)

    # 0.5 eV 步距下峰距倍数：双峰 3.0 eV 都保留
    be = np.arange(100, 106.5, 0.5)
    c = np.array([0, 0, 100, 0, 0, 0, 0, 0, 90, 0, 0, 0, 0], dtype=float)[: len(be)]
    peaks = [round(call(getitem, peak, 0), 2) for peak in call(find_peaks, call(XPSRegion, name="T", be=be, counts=c))]
    assert peaks == [101.0, 104.0]
    # 局部极大窗右端 i+3：i+4 处更强竞争峰不吞并窗内主峰
    be2 = np.arange(100, 109.5, 0.5)
    c2 = np.zeros(len(be2))
    c2[4] = 100
    c2[12] = 120
    peaks2 = [round(call(getitem, peak, 0), 2) for peak in call(find_peaks, call(XPSRegion, name="T", be=be2, counts=c2))]
    assert peaks2 == [105.0, 107.0, 101.0, 103.0]

    # 无峰但有状态表：返回空报告而非越界
    flat = call(XPSRegion, name="C1s", be=np.linspace(280, 292, 121), counts=np.full(121, 50.0))
    rep = call(identify_region, flat, kb, [flat])
    assert rep is not None and rep.be_measured is None

    # 无前缀主区域 + 只有带前缀俄歇 → 不跨位置借用，α′ 判据缺位
    cu2p = _gaussian_region("Cu2p", 932.6, lo=925, hi=945)
    prefixed = _gaussian_region("P5·CuLM2", 570.0, lo=560, hi=580)
    rep2 = call(identify_region, cu2p, kb, [cu2p, prefixed])
    require(rep2 is not None, "Cu2p 应给出归属报告")
    cu2o = _first(rep2.assignments, "Cu2O", key=lambda a: a.state)
    assert cu2o.alpha_measured is None


def test_state_inclusion_second_threshold():
    """入围判据第二阈值：z_be>3 且 3<z_alpha≤4 的候选仍应出局（直接单元）。"""
    from types import SimpleNamespace

    from autoxps.identify.engine import _ScoreContext, _score_state

    ctx = call(_ScoreContext, be_measured=932.6, ke_peak=916.6, presence={"Cu"}, all_regions=[], shift=0.0)
    st = SimpleNamespace(
        name="X", be=932.6 + 3.5 * 0.2, be_sigma=0.2, cross_checks=[],
        auger_ke=916.4, auger_sigma=0.2, auger_param=932.6 + 916.6 - 3.5 * 0.3,
        param_sigma=0.3,
    )  # z_be=3.5, z_alpha=3.5 → 原版出局
    assert call(_score_state, st, ctx) is None
    st2 = SimpleNamespace(
        name="Y", be=932.6, be_sigma=0.2, cross_checks=[],
        auger_ke=916.4, auger_sigma=0.2, auger_param=932.6 + 916.6 - 0.2,
        param_sigma=0.3,
    )  # z_be=0, z_alpha≈0.67 → 入围
    assert call(_score_state, st2, ctx) is not None


# ---- 峰提取、校准与打分的直接核对 -------------------------------------------------------------
def _axis(lo, hi, step=0.1):
    return np.round(np.arange(lo, hi + step / 2, step), 6)


def _spectrum(name, be, counts):
    return call(XPSRegion, name=name, be=be, counts=np.asarray(counts, float))


def test_net_counts_is_the_excess_over_the_line_joining_the_endpoints():
    from autoxps.identify.engine import net_counts

    be = _axis(280., 290.)
    ramp = 200. + 5. * (be - be[0])
    net = call(getitem, call(net_counts, _spectrum("T", be, ramp)), 1)
    np.testing.assert_allclose(net, 0.0, atol=1e-9)  # 纯线性谱：净谱为零
    peak = 1000. * np.exp(-((be - 285.) / .6) ** 2)
    net = call(getitem, call(net_counts, _spectrum("T", be, ramp + peak)), 1)
    np.testing.assert_allclose(net, peak, atol=1e-6)
    below = _spectrum("T", _axis(280., 290., 1.), [100.] + [40.] * 9 + [100.])
    assert call(getitem, call(net_counts, below), 1).tolist() == [0.] * 11  # 低于端点连线的部分截为零
    moved = call(net_counts, below, shift=1.5)
    assert call(getitem, call(getitem, moved, 0), 0) == 281.5  # 位移只加到能量轴上
    assert call(getitem, call(getitem, moved, 1), 10) == 0.0


def test_find_peaks_keeps_bumps_above_the_relative_threshold_in_height_order():
    from autoxps.identify.engine import net_counts

    be = _axis(280., 290.)

    def bump(centre):
        return np.exp(-((be - centre) / .5) ** 2)

    region = _spectrum("T", be, 100. + 2. * (be - be[0]) + 900. * (bump(285.) + .09 * bump(282.) + .05 * bump(288.)))
    peaks = call(find_peaks, region)
    assert [round(p[0], 3) for p in peaks] == [285.0, 282.0]  # 5% 的小鼓包低于 8% 的相对阈值
    smoothed = np.convolve(call(getitem, call(net_counts, region), 1), np.ones(5) / 5, mode="same")
    np.testing.assert_allclose([p[1] for p in peaks], [smoothed[50], smoothed[20]], rtol=1e-12)
    lowered = call(find_peaks, region, min_fraction=0.03)
    assert [round(p[0], 3) for p in lowered] == [285.0, 282.0, 288.0]


def test_calibration_shift_takes_the_lowest_binding_energy_among_the_strong_c1s_peaks():
    be = _axis(280., 292.)

    def c1s(*components):
        return _spectrum("C1s", be, 100. + sum(weight * np.exp(-((be - centre) / .5) ** 2) for centre, weight in components))

    oxygen = _spectrum("O1s", _axis(520., 540.), 100. + 900. * np.exp(-((_axis(520., 540.) - 531.) / .5) ** 2))
    assert call(calibration_shift, [oxygen, c1s((285.2, 900.))]) == pytest.approx(284.8 - 285.2, abs=1e-9)
    assert call(calibration_shift, [c1s((285.2, 900.), (286.5, 600.))]) == pytest.approx(-0.4, abs=1e-9)
    assert call(calibration_shift, [c1s((285.2, 900.), (283.5, 270.))]) == pytest.approx(-0.4, abs=1e-9)
    assert call(calibration_shift, [c1s((285.2, 900.), (283.6, 800.))]) == pytest.approx(1.2, abs=1e-9)
    assert call(calibration_shift, [oxygen]) == 0.0  # 没有 C1s 就不校准


def test_region_report_records_the_strongest_peak_and_the_applied_shift(kb):
    be = _axis(280., 290.)
    two_peaks = _spectrum("C1s", be, 100. + 900. * np.exp(-((be - 284.8) / .5) ** 2)
                          + 400. * np.exp(-((be - 286.5) / .5) ** 2))
    report = call(identify_region, two_peaks, kb, [two_peaks])
    require(report is not None, "C1s 应给出归属报告")
    assert report.region == "C1s" and report.shift_applied == 0.0
    assert report.be_measured == pytest.approx(284.8, abs=1e-9)
    moved = _spectrum("C1s", be, 100. + 900. * np.exp(-((be - 283.8) / .5) ** 2))
    shifted = call(identify_region, moved, kb, [moved], shift=1.0)
    require(shifted is not None, "施加位移后的 C1s 应给出归属报告")
    assert shifted.shift_applied == 1.0 and shifted.be_measured == pytest.approx(284.8, abs=1e-9)
    require(shifted.best is not None, "吸附碳峰应给出最可能的归属")
    assert shifted.best.z_total < 0.5


def test_auger_and_unrecognised_regions_are_not_identified(kb):
    auger = _spectrum("CuLM2", _axis(560., 580.), 100. + 900. * np.exp(-((_axis(560., 580.) - 570.) / .5) ** 2))
    survey = _spectrum("Survey", _axis(100., 1100., 1.), 100. + np.exp(-((_axis(100., 1100., 1.) - 300.) / 30.) ** 2))
    assert call(identify_region, auger, kb, [auger]) is None
    assert call(identify_region, survey, kb, [survey]) is None


def test_state_drops_out_only_when_peak_and_auger_parameter_both_disagree():
    from types import SimpleNamespace
    from autoxps.identify import engine

    context = call(engine._ScoreContext, be_measured=285.0, ke_peak=917.0, presence={"C"}, all_regions=[], shift=0.0)

    def state(**changes):
        fields = {"name": "X", "be": 285.3, "be_sigma": 0.2, "auger_ke": None, "auger_sigma": None,
                  "auger_param": None, "param_sigma": None, "cross_checks": []}
        return SimpleNamespace(**{**fields, **changes})

    near = call(engine._score_state, state(), context)
    require(near is not None, "峰位偏离 1.5σ 的化学态应入围")
    assert near.z_be == pytest.approx(1.5) and near.z_auger is None and near.z_alpha is None
    assert call(engine._score_state, state(be=286.5), context) is None  # 峰位偏离 7.5σ，且无俄歇参数可救
    auger_only = call(engine._score_state, state(auger_ke=917.0), context)
    require(auger_only is not None, "峰位吻合时记录俄歇动能偏差")
    assert auger_only.z_auger == pytest.approx(0.0) and auger_only.z_alpha is None
    rescued = call(engine._score_state, state(be=286.5, auger_param=1202.0), context)
    require(rescued is not None, "俄歇参数吻合时峰位偏离的化学态仍入围")
    assert rescued.z_be == pytest.approx(7.5) and rescued.z_alpha == pytest.approx(0.0)
    assert rescued.alpha_measured == pytest.approx(285.0 + 917.0)
    # 只有俄歇动能参考值、没有 α′ 参考值的化学态：动能吻合不构成挽回证据（判据是修正俄歇参数 α′）
    assert call(engine._score_state, state(be=286.5, auger_ke=917.0), context) is None
    both_off = state(be=286.5, auger_param=1200.0)  # α′ 偏 2.0 eV = 6.7σ
    assert call(engine._score_state, both_off, context) is None
