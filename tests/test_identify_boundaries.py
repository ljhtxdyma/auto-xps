"""识别引擎里不依赖知识库数据的取值约定：峰匹配容差、平滑核、局部极大窗口、俄歇谱配对与轨道表匹配。"""
from operator import getitem

import numpy as np
import pytest

from autoxps.core.context import effective_shift
from autoxps.core.model import XPSRegion
from autoxps.identify.engine import (
    _NOISE_GAP, ChargeShift, _auger_region, _count_noise, _formula_elements, _has_reference_peak, _ke_of_main_peak,
    _local_maxima, _match_orbital, _peak_clear_of_noise, _peaks_of_net, _presence, _primary_element,
    _reference_peaks, calibration_shift, charge_shift, find_peaks, identify_all, identify_region, net_counts,
    resolved_shift,
)
from autoxps.knowledge.textbook import ChemicalState, ElementKB, TextbookKB
from contracts import call, require

GRID = np.arange(775., 805.001, .05)
COUNTS = 10. + 1000. * np.exp(-((GRID - 780.) / .4) ** 2)


def spectrum(center):
    """落在网格点上的单峰：峰位就是中心，背景为 10 计数的直线。"""
    return call(XPSRegion, "Co2p", GRID, 10. + 1000. * np.exp(-((GRID - center) / .4) ** 2))


def element(symbol="Co", be=780., sigma=None, orbitals=("2p",)):
    """只含一张或几张轨道表的最小元素条目；不读取任何知识库文件。"""
    state = call(ChemicalState, name=f"{symbol} metal", be=be, be_sigma=sigma)
    return call(ElementKB, symbol=symbol, name_zh="元素", tables={orbital: [state] for orbital in orbitals})


def auger(name):
    return call(XPSRegion, name, GRID, COUNTS)


@pytest.mark.parametrize("sigma,accepted,rejected", [
    (None, 780.55, 780.65),  # 参考谱未给展宽：按下限 0.2 eV，容差 0.6 eV
    (0.5, 781.45, 781.55),   # 参考谱给了展宽：容差 3σ = 1.5 eV
])
def test_reference_peak_matches_within_three_sigmas_with_a_floor(sigma, accepted, rejected):
    cobalt = element(sigma=sigma)
    assert call(_has_reference_peak, spectrum(accepted), cobalt, 0.) is True
    assert call(_has_reference_peak, spectrum(rejected), cobalt, 0.) is False


def test_peak_height_is_the_five_point_smoothed_net_height():
    """净高按 5 点滑动平均给出，尺度与净谱一致（归一化核）。"""
    packed = call(net_counts, spectrum(780.))
    _, net = call(getitem, packed, 0), call(getitem, packed, 1)
    expected = float(np.convolve(net, np.ones(5) / 5, mode="same").max())
    peaks = call(find_peaks, spectrum(780.))
    assert [round(be, 6) for be, _ in peaks] == [780.]
    assert peaks[0][1] == pytest.approx(expected, rel=1e-12) and expected < 1000.


def test_local_maxima_are_compared_with_the_first_points_of_the_spectrum():
    """循环从第 3 个点开始，但比较窗口必须一直延伸到谱首：谱首下方的小起伏不是峰。"""
    be = np.arange(8.)
    bump_below_start = np.array([10., 1., 8., 7., 6., 5., 4., 3.])
    assert call(_local_maxima, be, bump_below_start, 0.) == []
    peak_inside = np.array([0., 0., 0., 3., 5., 4., 0., 0.])
    assert call(_local_maxima, be, peak_inside, 0.) == [(4., 5.)]


@pytest.mark.parametrize("state_name,elements", [
    ("CuInS2", {"Cu", "In", "S"}), ("Li_2O (lithium oxide)", {"Li", "O"}),
    ("FePO4 Phosphate", {"Fe", "P", "O"}), ("phosphate", set()),
])
def test_formula_elements_come_only_from_whole_formula_tokens(state_name, elements):
    """大写开头的英文备注词（Phosphate）不符合化学式语法，不得拆出元素符号。"""
    assert call(_formula_elements, state_name) == elements


def test_positioned_spectrum_pairs_only_with_the_auger_region_of_the_same_position():
    """带位置的主谱先找同位置的俄歇谱，找不到再退回无位置的那条；从不借用别的位置的俄歇谱。"""
    plain, positioned = auger("Cu LMM"), auger("P5·Cu LMM")
    assert call(_auger_region, [plain, positioned], "Cu", "P5") is positioned
    assert call(_auger_region, [plain, positioned], "Cu", "P6") is plain
    assert call(_auger_region, [plain, positioned], "Cu", "") is plain
    assert call(_auger_region, [positioned], "Cu", "P5") is positioned
    assert call(_auger_region, [positioned], "Cu", "P6") is None
    assert call(_auger_region, [positioned], "Cu", "") is None


@pytest.mark.parametrize("name", ["P5·Cu2p", "P5·Ni LMM", "P5·Cu survey", "OKLL"])
def test_auger_pairing_ignores_other_elements_and_non_auger_regions(name):
    assert call(_auger_region, [auger(name)], "Cu", "P5") is None


def test_orbital_table_is_matched_inside_the_region_name():
    cobalt = element(orbitals=("2p", "3s"))
    assert call(_match_orbital, call(XPSRegion, "Co2p3/2", GRID, COUNTS), cobalt) == "2p"
    assert call(_match_orbital, call(XPSRegion, "Co3s", GRID, COUNTS), cobalt) == "3s"
    assert call(_match_orbital, call(XPSRegion, "Co9z", GRID, COUNTS), cobalt) == "2p"  # 未知轨道退回第一张表


def kb_with(*elements):
    return call(TextbookKB, {entry.symbol: entry for entry in elements})


@pytest.mark.parametrize("name", ["Survey", "survey", "XPS Survey", "P4·Survey"])
def test_survey_scan_is_not_identified_as_an_element_region(name):
    """宽谱的名字以 S 开头，不能按元素符号当成 S 的谱区（Avantage 导出的宽谱工作表就叫 Survey）。"""
    sulfur = element("S", orbitals=("2p",))
    kb = kb_with(sulfur)
    scan = call(XPSRegion, name, GRID, COUNTS)
    assert call(_primary_element, scan, kb) is None
    assert call(identify_region, scan, kb, [scan]) is None
    assert call(_presence, [scan], kb, 0.) == set()
    assert call(identify_all, [scan], kb) == []


def test_core_level_region_of_the_same_element_is_still_identified():
    sulfur = element("S", orbitals=("2p",))
    region = call(XPSRegion, "S2p", GRID, COUNTS)
    assert call(_primary_element, region, kb_with(sulfur)) is sulfur
    assert call(_presence, [region], kb_with(sulfur), 0.) == {"S"}


# ---- 荷电参考峰的可靠性 -----------------------------------------------------------------------
NOISE = 63.  # 计数统计噪声 σ（约 4000 计数的泊松噪声）
CARBON = np.round(np.arange(279., 298. + .05, .1), 6)  # 0.1 eV 步长、191 个点的 C1s 窗口
SIGMA_PATTERN = 2.0966 * NOISE  # 逐点正负交替的计数：|一阶差分| 恒为 2 × NOISE，计数噪声没有统计涨落


def carbon_peak(centre, height):
    return height * np.exp(-((CARBON - centre) / .6) ** 2)  # 峰位落在偶数序号的点上：峰顶不因交替计数偏移


def noisy_c1s(seed, height=0., centre=284.8):
    """计数噪声上的 C1s；height 为吸附碳峰高（0 = 没有碳峰）。"""
    counts = 4000. + np.random.default_rng(seed).normal(0., NOISE, CARBON.size) + carbon_peak(centre, height)
    return call(XPSRegion, "C1s", CARBON, counts)


def pattern_c1s(*components):
    """没有统计涨落的"噪声"谱：计数在背景上逐点正负交替，计数噪声恒为 SIGMA_PATTERN；components 为 (峰位, 峰高)。"""
    counts = 4000. + NOISE * np.where(np.arange(CARBON.size) % 2, -1., 1.)
    return call(XPSRegion, "C1s", CARBON, counts + sum(carbon_peak(*component) for component in components))


def o1s_scan():
    be = np.round(np.arange(520., 541. + .05, .1), 6)
    return call(XPSRegion, "O1s", be, 1000. + 900. * np.exp(-((be - 531.) / .6) ** 2))


def test_count_noise_is_estimated_from_first_differences():
    assert call(_count_noise, [0., 2., 0., 2., 0., 2.]) == pytest.approx(1.0483 * 2)  # |差分|中位数 × 1.0483
    assert call(_count_noise, 1e6 + np.array([0., 2., 0., 2., 0., 2.])) == pytest.approx(1.0483 * 2)  # 背景高度无关
    slow = np.arange(2000.) * .05 + np.random.default_rng(0).normal(0., NOISE, 2000)
    assert call(_count_noise, slow) == pytest.approx(NOISE, rel=.05)  # 缓变背景（每点变化远小于噪声）不算噪声
    clean = 10. + 1000. * np.exp(-((GRID - 780.) / .4) ** 2)
    assert call(_count_noise, clean) == 0.  # 没有噪声的谱：峰外的相邻点完全相同


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_c1s_without_a_peak_clear_of_the_noise_is_not_a_charge_reference(seed):
    """只有计数噪声的 C1s（溅射掉表面碳的剖析循环、太弱的碳谱）不得给出荷电位移。

    噪声极大值照样被 find_peaks 当成峰，旧实现由此给出 ±10 eV 的随机位移。
    """
    noise_only = noisy_c1s(seed)
    assert len(call(find_peaks, noise_only)) > 1  # 前提：噪声极大值确实被当成了"峰"
    main = call(_reference_peaks, noise_only)
    require(len(main) > 0, "噪声极大值在参考峰里也看得到")
    assert call(getitem, call(getitem, main, 0), 1) < 2 * NOISE
    assert call(charge_shift, [noise_only]) == (None, "C1s 主峰与噪声不可分")
    assert call(calibration_shift, [noise_only]) == 0.
    faint = noisy_c1s(seed, 2. * NOISE)  # 峰高 2 倍噪声：与纯噪声不可分
    assert call(charge_shift, [faint]) == (None, "C1s 主峰与噪声不可分")
    flat = call(XPSRegion, "C1s", GRID[:5], np.full(5, 50.))
    assert call(charge_shift, [flat]) == (None, "C1s 无峰")


def test_a_single_end_point_does_not_decide_what_is_noise():
    """find_peaks 的背景线只过首尾两个计数点：一个点的噪声涨落就把整条净谱抬高或压低好几倍噪声。
    荷电参考峰的背景线取两端各 10 个点的中位数。"""
    dipped = noisy_c1s(0)
    dipped.counts[0] -= 5 * NOISE
    assert call(getitem, call(getitem, call(find_peaks, dipped), 0), 1) > 3 * NOISE  # 前提：噪声看起来像 3 倍噪声以上的峰
    assert call(getitem, call(_reference_peaks, dipped), 0)[1] < 2 * NOISE
    assert call(charge_shift, [dipped]) == (None, "C1s 主峰与噪声不可分")
    lifted = noisy_c1s(0, 6 * NOISE)
    lifted.counts[0] += 10 * NOISE
    assert call(getitem, call(getitem, call(find_peaks, lifted), 0), 1) < 3 * NOISE  # 前提：真实碳峰被压平
    assert call(calibration_shift, [lifted]) == pytest.approx(0., abs=0.15)


def smoothed_peak(centre, height):
    """高斯峰经 5 点滑动平均后在峰顶（偶数序号的点）的高度，直接按下标算出。"""
    index = int(round((centre - CARBON[0]) / (CARBON[1] - CARBON[0])))
    return float(np.convolve(carbon_peak(centre, height), np.ones(5) / 5, mode="same")[index])


def test_reference_peaks_come_from_a_line_through_the_medians_of_the_end_segments():
    """净谱 = 计数 − 过两端各 10 个点中位数的直线（最小 0）；峰的判据与 find_peaks 完全相同。"""
    sloped = call(XPSRegion, "C1s", CARBON, 500. + 40. * np.arange(CARBON.size) + carbon_peak(283.0, 3000.))
    assert call(_reference_peaks, sloped) == [(283.0, pytest.approx(smoothed_peak(283.0, 3000.)))]  # 斜背景被完整扣除
    plateau = pattern_c1s((284.8, 20 * SIGMA_PATTERN), (287.6, 8 * SIGMA_PATTERN))
    expected = [smoothed_peak(centre, height) + NOISE / 5 for centre, height in ((284.8, 20 * SIGMA_PATTERN), (287.6, 8 * SIGMA_PATTERN))]

    def heights(region):
        peaks = call(_reference_peaks, region)
        assert [be for be, _ in peaks[:2]] == [284.8, 287.6]  # 首个点的尖峰经 5 点平滑在第 3 个点留下 1/5 高的鼓包，排在后面
        return [height for _, height in peaks[:2]]

    assert heights(plateau) == pytest.approx(expected)  # 交替计数的中位数是 0：背景线就在 4000
    plateau.counts[0] += 9 * SIGMA_PATTERN  # 邻峰的尾部只抬高了第一个点：不进两端的中位数
    assert heights(plateau) == pytest.approx(expected)
    lowered = call(getitem, call(getitem, call(find_peaks, plateau), 0), 1)
    assert lowered < expected[0] - 5 * SIGMA_PATTERN  # 前提：find_peaks 的单点背景线被这个点带偏
    short = call(XPSRegion, "C1s", CARBON[:4], np.full(4, 100.))
    assert call(_reference_peaks, short) == []
    assert call(_peaks_of_net, CARBON[:4], np.array([0., 5., 0., 0.])) == []  # 不足 5 个点
    assert call(_peaks_of_net, CARBON[:6], np.zeros(6)) == []  # 净谱全零


def _net_above_end_medians(be, counts, edge):
    """按 _reference_peaks 的定义扣线性背景：两端各取 edge 个点，中位数连成直线，净谱最小为 0。"""
    x0, x1 = float(be[:edge].mean()), float(be[-edge:].mean())
    y0, y1 = float(np.median(counts[:edge])), float(np.median(counts[-edge:]))
    slope = (y1 - y0) / (x1 - x0)
    return np.maximum(counts - (y0 + (be - x0) * slope), 0.)


@pytest.mark.parametrize("points, edge, other", [(7, 1, 2), (12, 3, 2)])
def test_reference_peaks_take_a_quarter_of_the_points_at_each_end_on_short_spectra(points, edge, other):
    """不足 40 个点的谱两端各取 ⌊点数/4⌋ 个点，至少 1 个：7 个点取 1 个，12 个点取 3 个。
    背景是弯的（二次），两端取的点数不同，过中位数的直线就不同，参考峰的净高随之不同。"""
    be = np.arange(points, dtype=float)
    centre = points // 2
    counts = 1000. + 100. * be + 10. * be ** 2 + 1000. * np.exp(-((be - centre) / 2.) ** 2)
    region = call(XPSRegion, "C1s", be, counts)
    peaks = call(_reference_peaks, region)
    require(len(peaks) > 0, "短谱中央的峰应是参考峰")
    assert peaks == call(_peaks_of_net, be, _net_above_end_medians(be, counts, edge))
    assert peaks != call(_peaks_of_net, be, _net_above_end_medians(be, counts, other))


def test_peak_clear_of_the_counting_noise_is_a_charge_reference():
    """净高至少 3 倍计数噪声的峰才靠得住：2.5 倍的不算，3.5 倍的就算（弱峰的峰位照样准到 0.1 eV）。"""
    faint, clear = pattern_c1s((284.8, 2.5 * SIGMA_PATTERN)), pattern_c1s((284.8, 3.5 * SIGMA_PATTERN))
    assert call(_count_noise, faint.counts) == pytest.approx(SIGMA_PATTERN)
    assert call(charge_shift, [faint]) == (None, "C1s 主峰与噪声不可分")
    assert call(calibration_shift, [faint]) == 0.
    assert call(calibration_shift, [clear]) == pytest.approx(0., abs=0.05)
    shifted = pattern_c1s((283.0, 3.5 * SIGMA_PATTERN))
    assert call(charge_shift, [o1s_scan(), shifted]) == (pytest.approx(1.8, abs=0.05), "C1s 吸附碳")


def test_only_a_strong_lowest_binding_energy_peak_sets_the_reference():
    """吸附碳取最低结合能侧的强峰，强峰还必须脱离噪声：主峰 5 倍噪声时 2.75 倍的鼓包不算，
    主峰 10 倍噪声时 3.5 倍的鼓包不算，6 倍的才算。"""
    bump = (283.4, 0.55 * 5 * SIGMA_PATTERN)
    assert call(calibration_shift, [pattern_c1s((285.0, 5 * SIGMA_PATTERN), bump)]) == pytest.approx(-0.2, abs=0.05)
    assert call(calibration_shift, [pattern_c1s((285.0, 10 * SIGMA_PATTERN), (283.4, 3.5 * SIGMA_PATTERN))]) == pytest.approx(-0.2, abs=0.05)
    assert call(calibration_shift, [pattern_c1s((285.0, 10 * SIGMA_PATTERN), (283.4, 6 * SIGMA_PATTERN))]) == pytest.approx(1.4, abs=0.05)


def profile_region(name, sample, cycle_index, area, carbon=None):
    """剖析循环里的一条谱，带 PHI 导入器给出的来源、位置与循环序号元数据；carbon 为 (峰位, 峰高)，缺省没有碳峰。"""
    if name == "C1s":
        region = pattern_c1s(*([carbon] if carbon else []))
    else:
        region = o1s_scan()
    region.meta.update({"sample_id": sample, "source_path": "profile.pro", "cycle_index": cycle_index, "phi_area_id": area})
    return region


def surface_cycle(sample="surface", area=1):
    """表面循环：吸附碳在 283.0 eV（校准位移 +1.8 eV），C1s 不是组里的第一条谱。"""
    return [profile_region("O1s", sample, 0, area), profile_region("C1s", sample, 0, area, carbon=(283.0, 12 * SIGMA_PATTERN))]


def test_depth_profile_cycles_inherit_the_charge_shift_of_the_same_position():
    """溅射掉表面碳的循环没有可靠的 C1s：沿用同一来源、同一位置其他循环的校准，而不是从噪声里算位移。"""
    sputtered = [profile_region("C1s", "cycle 2", 1, 1), profile_region("O1s", "cycle 2", 1, 1)]
    regions = surface_cycle() + sputtered
    assert call(charge_shift, sputtered) == (None, "C1s 主峰与噪声不可分")
    assert call(charge_shift, regions[:2]) == (pytest.approx(1.8), "C1s 吸附碳")
    inherited = call(resolved_shift, sputtered[1], regions)
    assert (inherited.value, inherited.gap) == (pytest.approx(1.8), "")
    assert inherited.source == "沿用同位置剖析循环 1的 C1s 校准"
    assert call(effective_shift, sputtered[0], regions) == pytest.approx(1.8)
    manual = {"surface": -0.7}
    borrowed = call(resolved_shift, sputtered[1], regions, manual)
    assert (borrowed.value, borrowed.source) == (-0.7, "沿用同位置的手动荷电校准")
    own = call(resolved_shift, sputtered[1], regions, {"surface": -0.7, "cycle 2": 0.})
    assert (own.value, own.source) == (0., "手动荷电校准")  # 本循环显式的手动值（含 0）优先
    assert call(resolved_shift, regions[1], regions, manual) == ChargeShift(-0.7, source="手动荷电校准")


def test_charge_shift_is_never_inherited_across_positions_or_plain_samples():
    """别的位置、以及不是剖析循环的样本（同一文件里的多个样本块）互不借用校准。"""
    other_position = [profile_region("O1s", "area 2", 0, 2), profile_region("C1s", "area 2", 0, 2)]
    stranded = call(resolved_shift, other_position[0], surface_cycle() + other_position)
    assert stranded == ChargeShift(0., "荷电未校准：C1s 主峰与噪声不可分", "未校准，保留原轴")
    plain = surface_cycle("block 1")
    second = [profile_region("O1s", "block 2", None, 1), profile_region("C1s", "block 2", None, 1)]
    for region in plain + second:
        region.meta.pop("cycle_index")
    assert call(resolved_shift, second[0], plain + second).value == 0.
    assert call(effective_shift, second[0], plain + second) == 0.


def test_cycle_without_a_carbon_scan_inherits_and_stays_silent_when_nothing_is_available():
    """整个循环没测 C1s：沿用同位置的校准；无从沿用时不校准，也不算证据缺口（与没有 C1s 的样本一致）。"""
    no_carbon = [profile_region("O1s", "cycle 3", 2, 1)]
    inherited = call(resolved_shift, no_carbon[0], surface_cycle() + no_carbon)
    assert inherited == ChargeShift(pytest.approx(1.8), source="沿用同位置剖析循环 1的 C1s 校准")
    assert call(resolved_shift, no_carbon[0], no_carbon) == ChargeShift(0., source="未测 C1s")
    assert call(charge_shift, no_carbon) == (None, "无 C1s")


def test_uncalibrated_sample_marks_every_assignment_as_lacking_evidence():
    """有 C1s 却校准不了：保留原轴，并把每条归属降为"证据不足"，而不是按原轴给出高可信结论。"""
    kb = kb_with(element("C", be=284.8, orbitals=("1s",)), element("O", be=531., orbitals=("1s",)))
    gap = "荷电未校准：C1s 主峰与噪声不可分"
    stranded = call(identify_all, [noisy_c1s(0), o1s_scan()], kb)
    assert [report.region for report in stranded] == ["C1s", "O1s"]
    for report in stranded:
        assert (report.shift_applied, report.warnings) == (0., [gap])
        assert report.calibration == "未校准，保留原轴"
        assert all(a.evidence_gaps == [gap] for a in report.assignments)
    oxygen = [report for report in stranded if report.orbital == "1s" and report.element == "O"]
    assert len(oxygen) == 1 and oxygen[0].assignments  # C1s 没有峰、没有归属；O1s 的每条归属都带上缺口
    require(oxygen[0].best is not None, "未校准样本的 O1s 应有未否决的候选")
    assert oxygen[0].best.verdict == f"证据不足（需补测或复核：{gap}）"
    calibrated = call(identify_all, [pattern_c1s((284.8, 8 * SIGMA_PATTERN)), o1s_scan()], kb)
    assert [report.warnings for report in calibrated] == [[], []]
    assert [report.calibration for report in calibrated] == ["C1s 吸附碳"] * 2
    assert all(a.evidence_gaps == [] for report in calibrated for a in report.assignments)
    oxygen = [report for report in calibrated if report.element == "O"]
    assert len(oxygen) == 1 and oxygen[0].assignments, "按可靠的 C1s 校准后 O1s 的峰位落在参考值上"
    require(oxygen[0].best is not None, "校准后的 O1s 应有未否决的候选")
    assert oxygen[0].best.verdict == "高可信"


def test_reports_name_the_basis_of_their_charge_shift():
    """归属报告带上荷电位移的依据：界面据此说明哪些谱校准了、依据是什么，哪些谱没有校准。"""
    kb = kb_with(element("O", be=531., orbitals=("1s",)), element("C", be=284.8, orbitals=("1s",)))
    sputtered = [profile_region("C1s", "cycle 2", 1, 1), profile_region("O1s", "cycle 2", 1, 1)]
    regions = surface_cycle() + sputtered
    reports = call(identify_all, regions, kb)
    assert [report.calibration for report in reports] == ["C1s 吸附碳"] * 2 + ["沿用同位置剖析循环 1的 C1s 校准"] * 2
    assert [report.shift_applied for report in reports] == pytest.approx([1.8] * 4)
    manual = call(identify_all, regions, kb, {"surface": -.7})
    assert [(report.shift_applied, report.calibration) for report in manual] == [
        (-.7, "手动荷电校准")] * 2 + [(-.7, "沿用同位置的手动荷电校准")] * 2
    alone = call(identify_all, [o1s_scan()], kb)
    assert [(report.shift_applied, report.calibration, report.warnings) for report in alone] == [(0., "未测 C1s", [])]


# ---- 谱上有没有峰 --------------------------------------------------------------------------------
O_AXIS = np.round(np.arange(520., 541. + .05, .1), 6)  # 偶数序号的点：530.6
CU_AXIS = np.round(np.arange(925., 941. + .05, .1), 6)  # 偶数序号的点：932.4
AUGER_AXIS = np.round(np.arange(560., 581. + .05, .1), 6)  # 偶数序号的点：570.0


def noisy_scan(name, be, seed):
    """只有计数噪声的窄扫。"""
    return call(XPSRegion, name, be, 4000. + np.random.default_rng(seed).normal(0., NOISE, be.size))


def pattern_scan(name, be, centre, height):
    """没有统计涨落的"噪声"窄扫（同 pattern_c1s），带一个高为 height 的峰，峰位落在偶数序号的点上。"""
    counts = 4000. + NOISE * np.where(np.arange(be.size) % 2, -1., 1.) + height * np.exp(-((be - centre) / .6) ** 2)
    return call(XPSRegion, name, be, counts)


def wide_oxygen():
    """O 的唯一化学态，峰位容差 60 eV：窄扫的主峰落在窗口哪里都算匹配，测试不依赖噪声极大值的位置。"""
    return element("O", be=529., sigma=20., orbitals=("1s",))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_noise_only_scan_lacks_evidence_for_any_state(seed):
    """只有计数噪声的窄扫（要找的元素其实不在）：噪声极大值照样是"峰"，落在哪里全凭偶然。
    候选照样列出，但每条都带"主峰与噪声不可分"的证据缺口，也不算这个元素存在的证据。"""
    oxygen = wide_oxygen()
    kb = kb_with(oxygen)
    noise_only = noisy_scan("O1s", O_AXIS, seed)
    assert call(_has_reference_peak, noise_only, oxygen, 0.) is True  # 前提：噪声极大值匹配上了参考值
    report = call(identify_region, noise_only, kb, [noise_only])
    require(report is not None, "应给出归属报告")
    require(report.assignments, "噪声主峰匹配上了参考值")
    # 噪声谱连自己的元素都不支持：化学式里的 O 也算没有可用的窄扫峰
    assert [(a.evidence_gaps, a.verdict) for a in report.assignments] == [
        (["元素 O 无可用窄扫峰", _NOISE_GAP], "证据不足（需补测或复核：元素 O 无可用窄扫峰;主峰与噪声不可分）")]
    assert call(_presence, [noise_only], kb, 0.) == set()
    clear = pattern_scan("O1s", O_AXIS, 530.6, 6 * SIGMA_PATTERN)
    report = call(identify_region, clear, kb, [clear])
    require(report is not None, "应给出归属报告")
    assert [(a.state, a.evidence_gaps, a.verdict) for a in report.assignments] == [("O metal", [], "高可信")]
    assert call(_presence, [clear], kb, 0.) == {"O"}


def test_faint_peak_is_not_evidence_either():
    """净高 2.5 倍噪声的峰仍与噪声不可分，3.5 倍的才算有峰（与荷电参考峰是同一条线）。"""
    oxygen = element("O", be=530.6, orbitals=("1s",))
    kb = kb_with(oxygen)
    faint = pattern_scan("O1s", O_AXIS, 530.6, 2.5 * SIGMA_PATTERN)
    clear = pattern_scan("O1s", O_AXIS, 530.6, 3.5 * SIGMA_PATTERN)
    assert call(_peak_clear_of_noise, faint) is False
    assert call(_peak_clear_of_noise, clear) is True
    faint_report = call(identify_region, faint, kb, [faint])
    require(faint_report is not None, "弱峰的窄扫应给出归属报告")
    assert [a.evidence_gaps for a in faint_report.assignments] == [["元素 O 无可用窄扫峰", _NOISE_GAP]]
    assert call(_presence, [faint], kb, 0.) == set()
    clear_report = call(identify_region, clear, kb, [clear])
    require(clear_report is not None, "有峰的窄扫应给出归属报告")
    assert [(a.evidence_gaps, a.verdict) for a in clear_report.assignments] == [([], "高可信")]
    short = call(XPSRegion, "O1s", O_AXIS[:4], np.full(4, 100.))
    assert call(_peak_clear_of_noise, short) is False  # 不足 5 个点：没有峰


def test_noise_only_scan_does_not_support_the_elements_of_a_formula():
    """Cu2O 需要 O 的证据：O1s 只有计数噪声时不算，O1s 有脱离噪声的峰时才算。"""
    oxide = call(ChemicalState, name="Cu2O", be=932.4, be_sigma=0.3)
    copper = call(ElementKB, symbol="Cu", name_zh="铜", tables={"2p": [oxide]})
    oxygen = wide_oxygen()
    kb = kb_with(copper, oxygen)
    scan = pattern_scan("Cu2p", CU_AXIS, 932.4, 8 * SIGMA_PATTERN)
    noise_only = noisy_scan("O1s", O_AXIS, 0)
    assert call(_has_reference_peak, noise_only, oxygen, 0.) is True  # 前提：只看峰位的话，噪声极大值也算 O 的峰
    missing = call(identify_region, scan, kb, [scan, noise_only])
    require(missing is not None, "应给出归属报告")
    assert [a.evidence_gaps for a in missing.assignments] == [["元素 O 无可用窄扫峰"]]
    supported = pattern_scan("O1s", O_AXIS, 530.6, 6 * SIGMA_PATTERN)
    found = call(identify_region, scan, kb, [scan, supported])
    require(found is not None, "应给出归属报告")
    assert [a.evidence_gaps for a in found.assignments] == [[]]


def test_auger_peak_that_is_not_clear_of_the_noise_is_not_used():
    """俄歇区域只有计数噪声时动能无从测量：不拿噪声极大值当俄歇峰（那样俄歇参数只是随机数）。"""
    noise_only = noisy_scan("CuLM2", AUGER_AXIS, 0)
    assert len(call(find_peaks, noise_only)) > 1  # 前提：噪声极大值照样是"峰"
    assert call(_ke_of_main_peak, noise_only, 1486.6, 0.) is None
    clear = pattern_scan("CuLM2", AUGER_AXIS, 570.0, 6 * SIGMA_PATTERN)
    assert call(_ke_of_main_peak, clear, 1486.6, 0.) == pytest.approx(1486.6 - 570.0)
# ---- 区域名 → 元素 ----------------------------------------------------------------------------
@pytest.mark.parametrize("name", [
    "Survey", "su1s", "Su1s", "Custom2", "Wide", "WideScan", "Unknown", "Valence", "VB",
    "O KVV", "Cu LMM", "ZnLM2", "OKLL", "P13·XPS Survey",
])
def test_only_a_core_level_name_is_an_element_region(name):
    """只有"元素符号 + 壳层数"的命名才是芯能级区域。

    按前缀取元素会把 PHI 宽谱 Su1s 当成 S、Custom2 当成 Cu、Wide 当成 W、Unknown 当成 U。
    """
    kb = kb_with(*(element(symbol, orbitals=(orbital,)) for symbol, orbital in
                   [("S", "2p"), ("Cu", "2p"), ("W", "4f"), ("U", "4f"), ("O", "1s"), ("V", "2p")]))
    region = call(XPSRegion, name, GRID, COUNTS)
    assert call(_primary_element, region, kb) is None
    assert call(identify_region, region, kb, [region]) is None
    assert call(_presence, [region], kb, 0.) == set()


@pytest.mark.parametrize("name,symbol,orbital", [
    ("Cu2p3", "Cu", "2p"), ("C 1s", "C", "1s"), ("C1s scan", "C", "1s"), ("P5·Cu2p", "Cu", "2p"),
    ("Sn3d5", "Sn", "3d"), ("C_1s", "C", "1s"), ("Fe2p3/2", "Fe", "2p"), ("Co3s", "Co", "3s"),
])
def test_core_level_names_with_a_shell_number_resolve_to_their_element(name, symbol, orbital):
    entry = element(symbol, orbitals=(orbital,))
    region = call(XPSRegion, name, GRID, COUNTS)
    resolved = call(_primary_element, region, kb_with(entry))
    require(resolved is not None, f"{name!r} 应识别为 {symbol} 的芯能级区域")
    assert resolved.symbol == symbol
    assert call(_match_orbital, region, resolved) == orbital
