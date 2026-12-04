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
from autoxps.knowledge.textbook import TextbookKB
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
    pass_states = {a.state: a for a in report_pass.assignments}
    assert not pass_states["Li_2O"].veto
    veto_states = {a.state: a for a in report_veto.assignments}
    assert veto_states["Li_2O"].veto
    assert any("伴峰缺失" in r for r in veto_states["Li_2O"].veto_reasons)


def test_identify_all_skips_auger_and_survey(regions, kb):
    reports = call(identify_all, regions, kb)
    names = [r.region for r in reports]
    assert not any("LM" in n.upper() for n in names)  # 俄歇区域只作辅助
    assert not any("Survey" in n for n in names)
    zr = _first(reports, "Zr3d", key=lambda r: r.orbital)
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
    cu_i = call(next, (a for a in rep.assignments if a.state == "CuI"))
    assert cu_i.z_be == pytest.approx(0.10 / 0.2, abs=0.3)
    # 入围阈值 z_be≤3：3.4σ 在、3.7σ 出
    c_in = _gaussian_region("C1s", 284.8 + 2.8 * 0.3)
    names_in = {a.state for a in call(identify_region, c_in, kb, [c_in]).assignments}
    assert "C-C/C-H(吸附碳)" in names_in
    c_out = _gaussian_region("C1s", 284.8 + 3.6 * 0.3)
    names_out = {a.state for a in call(identify_region, c_out, kb, [c_out]).assignments}
    assert "C-C/C-H(吸附碳)" not in names_out
    # 交叉峰容差 3σ：3.2σ 外 → 缺失否决；2.8σ 内 → 通过
    li = _gaussian_region("Li1s", 55.6, lo=45, hi=65)
    far = _gaussian_region("O1s", 528.5 + 3.2 * 0.5, lo=520, hi=540)
    near = _gaussian_region("O1s", 528.5 + 2.8 * 0.5, lo=520, hi=540)
    s_far = {a.state: a for a in call(identify_region, li, kb, [li, far]).assignments}
    assert any("伴峰缺失" in r for r in s_far["Li_2O"].veto_reasons)
    s_near = {a.state: a for a in call(identify_region, li, kb, [li, near]).assignments}
    assert not s_near["Li_2O"].veto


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
    cu2o = call(next, (a for a in rep.assignments if a.state == "Cu2O"))
    assert cu2o.alpha_measured is not None
    assert cu2o.alpha_measured == pytest.approx(932.60 + 916.60, abs=0.4)
    assert cu2o.z_alpha is not None


def test_auger_z_scores_exact_values(regions, kb):
    """俄歇判据 z 精确值（地板 0.3）：P5 真实 Cu2p/CuLM2。"""
    cu2p = call(next, (r for r in regions if r.name == "P5·Cu2p"))
    rep = call(identify_region, cu2p, kb, regions)
    cu2o = call(next, (a for a in rep.assignments if a.state == "Cu2O"))
    assert cu2o.z_auger == pytest.approx(abs(916.68 - 916.40) / 0.3, abs=0.4)
    assert cu2o.z_alpha == pytest.approx(abs(1849.30 - 1849.17) / 0.32, abs=0.3)


def test_match_orbital_multi_table_element(kb):
    """多表元素（P2p/P2s）：区域名精确路由到对应轨道表。"""
    p2s = _gaussian_region("P2s", 190.7, lo=185, hi=196)
    rep = call(identify_region, p2s, kb, [p2s])
    assert rep.orbital == "P2s"
    assert rep.best is not None and "PO" in rep.best.state


def test_engine_kill_batch_round3(kb):
    """杀灭批第三轮：入围阈值余量、俄歇 σ 回退地板、峰距/窗宽、无峰守卫、前缀回退。"""
    from types import SimpleNamespace

    from autoxps.identify.engine import _apply_auger_scores, _ScoreContext

    # 入围阈值：z≈1.5 稳进；z≈3.3 稳出（3.0 边界两侧且远离 4.0）
    c_in = _gaussian_region("C1s", 284.8 + 1.5 * 0.3)
    names_in = {a.state for a in call(identify_region, c_in, kb, [c_in]).assignments}
    assert "C-C/C-H(吸附碳)" in names_in
    c_out = _gaussian_region("C1s", 284.8 + 3.1 * 0.3)
    names_out = {a.state for a in call(identify_region, c_out, kb, [c_out]).assignments}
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
    cu2o = call(next, (a2 for a2 in rep2.assignments if a2.state == "Cu2O"))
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
