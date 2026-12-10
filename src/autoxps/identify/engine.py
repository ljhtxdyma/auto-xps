"""化学态识别引擎：把教材知识库的"金律"施加到实测谱上。

对每个区域：
1. 荷电校准（金律 0）：有可靠的 C1s 吸附碳峰时按 284.8 eV 求全局位移；峰与噪声不可分时
   剖析循环沿用同位置的校准，否则保留原轴并把归属标为"荷电未校准"
2. 主峰提取：线性背景 + 平滑 + 局部极大；主峰净高不足 3 倍计数噪声的谱算作没有峰
   （只有计数噪声的窄扫照样找得到"峰"，候选的峰位降为"证据不足"，也不算元素存在的证据）
3. 化学态打分（归一化偏差 z）：
   - 峰位 z_be = |BE实测 − BE参考| / max(σ, 0.2)
   - 俄歇动能 z_auger、修正俄歇参数 z_alpha（最强判据，能解开 Cu0/Cu+ 简并）
   - 跨元素确认：充分覆盖的实测谱缺少明确伴峰 → 否决；缺测 → 证据不足
4. 输出排序候选 + 可信级 + 元素级注意事项（重合峰/分峰方法/辐照提醒）
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from autoxps.core.model import XPSRegion
from autoxps.core.context import orbital_name, sample_key
from autoxps.knowledge.textbook import CrossCheck, ElementKB, TextbookKB

_FORMULA_TOKEN_RE = re.compile(r"^(?:[A-Z][a-z]?\d*)+$")
_ELEMENT_RE = re.compile(r"[A-Z][a-z]?")
_ALWAYS_ALLOWED = {"H"}  # XPS 无法探测氢，不要求含氢化学态补测氢谱
_CORE_LEVEL_RE = re.compile(r"^([A-Z][a-z]?)\s*[\s._(-]*\d")  # 元素符号后紧跟壳层数：Cu2p3、C 1s、C1s scan


def _formula_elements(state_name: str) -> set[str]:
    """从化学态名解析公式 token 所需元素（``CuInS2`` → {Cu, In, S}）。

    只接受完整匹配化学式语法的 token，避免英文备注词（phosphate 等）误判。
    """
    elements: set[str] = set()
    for token in re.split(r"[\s(（·]", state_name):
        token = token.split(")")[0].replace("_", "")
        if token and _FORMULA_TOKEN_RE.match(token):
            elements |= set(_ELEMENT_RE.findall(token))
    return elements


def _presence(all_regions: list[XPSRegion], kb: TextbookKB, shift: float) -> set[str]:
    """同样本已测核心轨道的可用峰支持；无支持只表示证据缺口。只有计数噪声的窄扫不算支持。"""
    symbols: set[str] = set()
    for r in all_regions:
        element = _primary_element(r, kb)
        if element is not None and _peak_clear_of_noise(r) and _has_reference_peak(r, element, shift):
            symbols.add(element.symbol)
    return symbols


def _has_reference_peak(region: XPSRegion, element: ElementKB, shift: float) -> bool:
    token = _clean_name(orbital_name(region)).replace(" ", "").replace("_", "")
    orbital = _match_orbital(region, element)
    if orbital not in token:
        return False
    states = element.tables.get(orbital, [])
    peaks = find_peaks(region, shift)
    return any(
        abs(peak - state.be) <= 3 * max(state.be_sigma or _MIN_SIGMA, _MIN_SIGMA)
        for state in states if state.be is not None
        for peak, _ in peaks
    )

ADSORBED_C_C = 284.8  # 金律 0：吸附碳 C—C/C—H 校准参考
_REFERENCE_EDGE_POINTS = 10  # 可靠峰的线性背景：谱的两端各取这么多点的中位数（见 _reference_peaks）
_MIN_PEAK_SNR = 3.0  # 峰净高至少为计数噪声的 3 倍才算有峰：背景取两端中位数后，纯噪声谱的主峰不到 2.7 倍
_NOISE_GAP = "主峰与噪声不可分"  # 证据缺口：谱上没有脱离计数噪声的峰，候选的峰位只是噪声极大值的位置
_MIN_SIGMA = 0.2
_VERDICTS = ((1.0, "高可信"), (2.0, "可信"), (3.5, "存疑"), (float("inf"), "不符"))


@dataclass
class Assignment:
    """一个化学态候选的完整打分。"""

    state: str
    be_ref: float
    z_be: float
    z_auger: float | None = None
    z_alpha: float | None = None
    alpha_measured: float | None = None
    cross: list[tuple[CrossCheck, str]] = field(default_factory=list)  # (判据, 通过/缺失/无谱)
    veto_reasons: list[str] = field(default_factory=list)
    evidence_gaps: list[str] = field(default_factory=list)

    @property
    def veto(self) -> bool:
        return bool(self.veto_reasons)

    @property
    def z_total(self) -> float:
        """已测判据 z 的均方根；证据完整性另行提示，不改变排序。"""
        zs = [self.z_be] + [z for z in (self.z_auger, self.z_alpha) if z is not None]
        return float(np.sqrt(sum(z * z for z in zs) / len(zs)))

    @property
    def verdict(self) -> str:
        if self.veto_reasons:
            return ("否决(" + ";".join(self.veto_reasons)) + ")"
        label = _confidence_label(self.z_total)
        if not self.evidence_gaps:
            return label
        prefix = label + "；" if label in {"存疑", "不符"} else ""
        return ((prefix + "证据不足（需补测或复核：") + ";".join(self.evidence_gaps)) + "）"


def _confidence_label(z: float) -> str:
    for bound, label in _VERDICTS:
        if z < bound:
            return label
    return "不符"


@dataclass
class RegionReport:
    region: str
    element: str
    orbital: str
    be_measured: float | None
    shift_applied: float
    assignments: list[Assignment] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    source: str = ""
    calibration: str = ""  # 荷电位移的依据（ChargeShift.source）：手动、本组 C1s、沿用的同位置校准、未测 C1s 或未能校准

    @property
    def best(self) -> Assignment | None:
        """已测判据中偏差最小的未否决候选；不等于证据完整。"""
        live = [a for a in self.assignments if not a.veto]
        return min(live, key=lambda a: a.z_total) if live else None


def net_counts(region: XPSRegion, shift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """端点线性背景扣除后的净谱（be 已应用校准位移）。"""
    be = region.be + shift
    counts = region.counts
    bg = np.interp(be, [be[0], be[-1]], [counts[0], counts[-1]])
    return be, np.maximum(counts - bg, 0.0)


def _peaks_of_net(be: np.ndarray, net: np.ndarray, min_fraction: float = 0.08):
    """净谱上的峰 [(BE, 净高)]，按净高降序：5 点平滑 + 局部极大 + 最小间距 3 点。"""
    if len(net) < 5 or net.max() <= 0:
        return []
    kernel = np.ones(5) / 5
    smooth = np.convolve(net, kernel, mode="same")
    threshold = smooth.max() * min_fraction
    peaks = _local_maxima(be, smooth, threshold)
    return _dedup_by_distance(peaks, 3 * (be[1] - be[0]))


def find_peaks(region: XPSRegion, shift: float = 0.0, min_fraction: float = 0.08):
    """返回 [(BE, 净高)]，按净高降序（峰的判据见 _peaks_of_net）。"""
    be, net = net_counts(region, shift)
    return _peaks_of_net(be, net, min_fraction)


def _local_maxima(be: np.ndarray, smooth: np.ndarray, threshold: float):
    """平滑谱上的局部极大（±3 点窗口内最高且过阈值）。"""
    peaks: list[tuple[float, float]] = []
    for i in range(2, len(smooth) - 2):
        window = smooth[max(0, i - 3) : i + 4]
        if smooth[i] == window.max() and smooth[i] >= threshold:
            peaks.append((float(be[i]), float(smooth[i])))
    peaks.sort(key=lambda p: -p[1])
    return peaks


def _dedup_by_distance(peaks: list[tuple[float, float]], min_sep: float):
    """按强度降序保留互不靠近的峰。"""
    kept: list[tuple[float, float]] = []
    for be_pk, height in peaks:
        if all(abs(be_pk - b2) > min_sep for b2, _ in kept):
            kept.append((be_pk, height))
    return kept


def _is_c1s(region: XPSRegion) -> bool:
    return _clean_name(orbital_name(region)) == "C1s"


def _count_noise(counts: np.ndarray) -> float:
    """计数噪声 σ：|一阶差分| 的中位数 × 1.0483（白噪声；峰与缓变背景几乎不影响中位数）。"""
    return float(1.0483 * np.median(np.abs(np.diff(np.asarray(counts, dtype=float)))))


def _reference_peaks(region: XPSRegion) -> list[tuple[float, float]]:
    """谱上靠得住的峰 [(BE, 净高)]，按净高降序：峰的判据同 find_peaks，线性背景改过两端的 _REFERENCE_EDGE_POINTS
    个点的中位数。荷电校准和"谱上有没有峰"（_peak_clear_of_noise）都看这里的峰高。

    find_peaks 的背景线只过首尾两个计数点：单点的计数噪声会把整条净谱抬高或压低约 1 倍噪声，纯噪声谱的
    "主峰"因此能到 3 倍噪声以上，看起来像可靠的参考。取中位数后这种整体偏移只剩约 0.3 倍噪声。
    """
    be, counts = region.be, region.counts
    edge = max(1, min(len(counts) // 4, _REFERENCE_EDGE_POINTS))
    x0, x1 = float(be[:edge].mean()), float(be[-edge:].mean())
    if not x1 > x0:
        return []
    y0, y1 = float(np.median(counts[:edge])), float(np.median(counts[-edge:]))
    slope = (y1 - y0) / (x1 - x0)
    net = np.maximum(counts - (y0 + (be - x0) * slope), 0.0)
    return _peaks_of_net(be, net)


def _peak_clear_of_noise(region: XPSRegion) -> bool:
    """谱的主峰与计数噪声可分：净高至少 _MIN_PEAK_SNR 倍计数噪声（峰见 _reference_peaks）；没有这样的峰 → False。"""
    peaks = _reference_peaks(region)
    return bool(peaks) and peaks[0][1] >= _MIN_PEAK_SNR * _count_noise(region.counts)


def _charge_shift(c1s: XPSRegion | None) -> tuple[float | None, str]:
    """C1s 吸附碳最低结合能的强峰（≥ 主峰 50%，且净高脱离噪声）对齐 284.8 eV；返回 (位移, 说明)。

    位移为 None 表示这条 C1s 不是可靠的荷电参考：没有峰，或主峰与计数噪声不可分
    （溅射掉表面碳的剖析循环、太弱的碳谱都是如此），此时从噪声极大值算出的"位移"是随机的。
    """
    if c1s is None:
        return None, "无 C1s"
    peaks = _reference_peaks(c1s)
    if not peaks:
        return None, "C1s 无峰"
    if not _peak_clear_of_noise(c1s):
        return None, "C1s 主峰与噪声不可分"
    floor = _MIN_PEAK_SNR * _count_noise(c1s.counts)
    # 吸附碳取最低 BE 侧的强峰（避免 C-O/C=O 分量干扰校准）；与噪声不可分的鼓包不算强峰
    strong = [p for p in peaks if p[1] >= max(0.5 * peaks[0][1], floor)]
    be_low = min(p[0] for p in strong)
    return float(ADSORBED_C_C - be_low), "C1s 吸附碳"  # 位移 = 参考 − 实测（加到实测轴上）


def charge_shift(regions: list[XPSRegion]) -> tuple[float | None, str]:
    """这组谱的 C1s 荷电位移及其依据（见 _charge_shift）；没有可靠的 C1s 参考时位移为 None。"""
    return _charge_shift(next((r for r in regions if _is_c1s(r)), None))


def calibration_shift(regions: list[XPSRegion]) -> float:
    """金律 0：以 C1s 吸附碳主峰对 284.8 eV 求全局荷电位移（无 C1s 或参考不可靠 → 0）。"""
    shift, _ = charge_shift(regions)
    return 0.0 if shift is None else shift


def _clean_name(name: str) -> str:
    return name.split("·")[-1].strip()


def _auger_region(regions: list[XPSRegion], symbol: str, prefix: str = "") -> XPSRegion | None:
    """找该元素的俄歇区域；有多位置数据时优先取同位置前缀（P5·Cu2p ↔ P5·CuLM2）。"""
    def _match(r: XPSRegion, want_prefix: str) -> bool:
        token = _clean_name(orbital_name(r))
        if not token.startswith(symbol) or not any(
            k in token.upper() for k in ("LMM", "LM", "KLL")
        ):
            return False
        has_prefix = "·" in r.name
        return (want_prefix and r.name.split("·")[0] == want_prefix) or (
            not want_prefix and not has_prefix
        )

    for want in (prefix, ""):
        for r in regions:
            if _match(r, want):
                return r
    return None


def _regions_for(regions: list[XPSRegion], orbital: str) -> list[XPSRegion]:
    target = orbital.replace(" ", "").replace("_", "")
    return [r for r in regions if _clean_name(orbital_name(r)).replace(" ", "").replace("_", "") == target]


def _same_sample_regions(regions: list[XPSRegion], region: XPSRegion) -> list[XPSRegion]:
    key = sample_key(region)
    return [candidate for candidate in regions if sample_key(candidate) == key]


def identify_region(
    region: XPSRegion,
    kb: TextbookKB,
    all_regions: list[XPSRegion],
    shift: float = 0.0,
) -> RegionReport | None:
    """对一个核心能级区域做化学态归属。

    俄歇区域（Cu LM2 等）只作辅助判据，不作为主识别对象；
    非元素区域（Survey/日志）返回 None。
    """
    element = _primary_element(region, kb)
    if element is None:
        return None
    orbital = _match_orbital(region, element)
    states = element.tables.get(orbital, [])
    report = _new_report(region, element, orbital, shift)
    peaks = find_peaks(region, shift=shift)
    if not peaks or not states:
        return report
    report.be_measured = peaks[0][0]
    all_regions = _same_sample_regions(all_regions, region)
    prefix = region.name.split("·")[0] if "·" in region.name else ""
    auger_region = _auger_region(all_regions, element.symbol, prefix)
    presence = _presence(all_regions, kb, shift)
    hv = float(region.meta.get("hv", 1486.6))
    ke_peak = _ke_of_main_peak(auger_region, hv, shift)
    ctx = _ScoreContext(
        be_measured=report.be_measured, ke_peak=ke_peak, presence=presence,
        all_regions=all_regions, shift=shift,
    )
    for state in states:
        assignment = _score_state(state, ctx)
        if assignment is not None:
            report.assignments.append(assignment)
    report.assignments.sort(key=lambda a: a.z_total)
    _mark_noise_only(region, report.assignments)
    return report


def _mark_noise_only(region: XPSRegion, assignments: list[Assignment]) -> None:
    """主峰与噪声不可分的谱：候选的峰位只是噪声极大值的位置，每条归属带上证据缺口（可信级随之降为证据不足）。"""
    if _peak_clear_of_noise(region):
        return
    for assignment in assignments:
        assignment.evidence_gaps.append(_NOISE_GAP)


@dataclass
class _ScoreContext:
    """一次区域归属中各候选共享的测量上下文。"""

    be_measured: float
    ke_peak: float | None
    presence: set[str]
    all_regions: list[XPSRegion]
    shift: float


def _ke_of_main_peak(auger_region: XPSRegion | None, hv: float, shift: float) -> float | None:
    """俄歇区域最强峰的动能（无俄歇区域，或其主峰与噪声不可分 → None）。"""
    if auger_region is None or not _peak_clear_of_noise(auger_region):
        return None
    peaks = find_peaks(auger_region, shift=shift)
    return hv - peaks[0][0] if peaks else None


def _score_state(state, ctx: _ScoreContext) -> Assignment | None:
    """按金律给一个化学态打分；峰位与俄歇参数都明显偏离 → 不入围。"""
    if state.be is None:
        return None
    z_be = abs(ctx.be_measured - state.be) / max(state.be_sigma or _MIN_SIGMA, _MIN_SIGMA)
    assignment = Assignment(state=state.name, be_ref=state.be, z_be=z_be)
    missing = (_formula_elements(state.name) - ctx.presence) - _ALWAYS_ALLOWED
    if missing:
        assignment.evidence_gaps.append(("元素 " + "/".join(sorted(missing))) + " 无可用窄扫峰")
    _apply_auger_scores(state, assignment, ctx)
    _score_cross_checks(state, assignment, ctx)
    if z_be > 3.0 and (assignment.z_alpha is None or assignment.z_alpha > 3.0):
        return None  # 峰位与俄歇参数双双偏离，直接出局
    return assignment


def _apply_auger_scores(state, assignment: Assignment, ctx: _ScoreContext) -> None:
    """俄歇动能与修正俄歇参数判据（有俄歇区域且该状态有参考值时）。"""
    if ctx.ke_peak is None:
        return
    if state.auger_ke is not None:
        assignment.z_auger = abs(ctx.ke_peak - state.auger_ke) / max(
            state.auger_sigma or 0.3, 0.3
        )
    if state.auger_param is not None:
        assignment.alpha_measured = ctx.be_measured + ctx.ke_peak
        assignment.z_alpha = abs(assignment.alpha_measured - state.auger_param) / max(
            state.param_sigma or 0.3, 0.3
        )


def _score_cross_checks(state, assignment: Assignment, ctx: _ScoreContext) -> None:
    """仅充分覆盖的显式伴峰测量可提供反证；缺测不否决。"""
    for check in state.cross_checks:
        status = _cross_check_status(check, ctx)
        assignment.cross.append((check, status))
        if status == "缺失":
            assignment.veto_reasons.append(f"伴峰缺失 {check.region}@{check.be:.1f}")
        elif status != "通过":
            assignment.evidence_gaps.append(f"{check.region}@{check.be:.1f} {status}")


def _cross_check_status(check: CrossCheck, ctx: _ScoreContext) -> str:
    regions = _regions_for(ctx.all_regions, check.region)
    if not regions:
        return "无对应谱"
    tolerance = 3 * max(check.sigma, 0.3)
    for region in regions:
        if any(abs(peak - check.be) <= tolerance for peak, _ in find_peaks(region, ctx.shift)):
            return "通过"
    if any(_covers_check(region, check, ctx.shift) for region in regions):
        return "缺失"
    return "参考窗口覆盖或采样不足"


def _covers_check(region: XPSRegion, check: CrossCheck, shift: float) -> bool:
    """完整容差窗及窗内至少 5 点，避免宽而稀疏的测量产生假反证。"""
    axis = region.be + shift
    tolerance = 3 * max(check.sigma, 0.3)
    lo, hi = check.be - tolerance, check.be + tolerance
    return bool(axis[0] <= lo and axis[-1] >= hi and np.count_nonzero((axis >= lo) & (axis <= hi)) >= 5)


def _new_report(
    region: XPSRegion, element: ElementKB, orbital: str, shift: float
) -> RegionReport:
    report = RegionReport(
        region=region.name,
        element=element.symbol,
        orbital=orbital,
        be_measured=None,
        shift_applied=shift,
    )
    if element.overlapping:
        report.warnings.append(f"重合谱峰: {element.overlapping}")
    return report


def _primary_element(region: XPSRegion, kb: TextbookKB) -> ElementKB | None:
    """元素的芯能级区域 → 元素；俄歇区域、宽谱与认不出的命名 → None（不作为主识别对象）。"""
    token = _clean_name(orbital_name(region))
    # 只有"元素符号 + 壳层数"的命名（Cu2p3、C 1s、C1s scan）才是芯能级区域。按前缀取元素会把
    # 宽谱 Su1s（PHI）当成 S、Custom2 当成 Cu、Wide 当成 W，俄歇谱 Cu LMM 也会被当成芯能级。
    match = _CORE_LEVEL_RE.match(token)
    if match is None:
        return None
    return kb.elements.get(match.group(1))


def _match_orbital(region: XPSRegion, element: ElementKB) -> str:
    token = _clean_name(orbital_name(region)).replace(" ", "")
    for orb in element.tables:
        if orb in token or token.startswith(orb):
            return orb
    if "main" in element.tables:
        return "main"
    named = re.match(r"[A-Z][a-z]?\d[spdf]", token)  # 谱自己的轨道记号（元素符号、壳层数、亚层），从名字开头取
    if named is not None:
        return named.group()  # 知识库没有这个轨道的表：保留谱自己的轨道名，不借第一张表的
    return next(iter(element.tables), "main")


def identify_all(
    regions: list[XPSRegion], kb: TextbookKB, manual_shifts: dict[str, float] | None = None,
) -> list[RegionReport]:
    """按样本校准与归属，C1s、俄歇及跨元素判据仅取同一样本。

    未能校准的样本（有 C1s 却没有可靠参考峰）保留原轴，每条归属都带上"荷电未校准"的证据缺口，
    可信级随之降为"证据不足"，而不是按原轴给出高可信结论。
    """
    groups: dict[str, list[XPSRegion]] = {}
    for region in regions:
        groups.setdefault(sample_key(region), []).append(region)
    resolved = {
        key: resolved_shift(group[0], regions, manual_shifts)
        for key, group in groups.items()
    }
    reports = []
    for region in regions:
        key = sample_key(region)
        shift = resolved[key]
        report = identify_region(region, kb, groups[key], shift=shift.value)
        if report is not None:
            report.source = str(region.meta.get("source_path") or region.meta.get("source", ""))
            report.calibration = shift.source
            if shift.gap:
                report.warnings.append(shift.gap)
                for assignment in report.assignments:
                    assignment.evidence_gaps.append(shift.gap)
            reports.append(report)
    return reports


@dataclass(frozen=True)
class ChargeShift:
    """一个样本组的有效荷电位移及其依据。"""

    value: float
    gap: str = ""  # 非空：未能校准，归属结论必须提示复核
    source: str = ""  # 位移的依据：手动、本组 C1s、沿用的同位置剖析循环；未测 C1s；未校准，保留原轴


def _cycle_family(region: XPSRegion) -> tuple[str, str] | None:
    """剖析循环所属的校准族：同一来源文件的同一位置。溅射掉表面碳的循环沿用同族的校准。"""
    cycle = region.meta.get("cycle_index")
    if cycle is None or not region.meta.get("source_path"):
        return None
    return str(region.meta["source_path"]), str(region.meta.get("phi_area_id"))


def _unresolved_shift(reason: str) -> ChargeShift:
    """没能校准时的零位移及其依据：没测 C1s 的样本不校准也不标注（"没测"不是"不可靠"）；
    有 C1s 却不可靠的保留原轴并标注。"""
    if reason == "无 C1s":
        return ChargeShift(0.0, source="未测 C1s")
    return ChargeShift(0.0, f"荷电未校准：{reason}", "未校准，保留原轴")


def _first_member_of_each_sample(regions: list[XPSRegion]) -> dict[str, XPSRegion]:
    """每个样本组在 regions 里的第一条谱（用来按组遍历同一位置的剖析循环）。"""
    first: dict[str, XPSRegion] = {}
    for candidate in regions:
        first.setdefault(sample_key(candidate), candidate)
    return first


def _c1s_of_each_sample(regions: list[XPSRegion]) -> dict[str, XPSRegion]:
    """每个样本组的第一条 C1s 谱（没测 C1s 的组不在表里）。"""
    reference: dict[str, XPSRegion] = {}
    for candidate in regions:
        key = sample_key(candidate)
        if key not in reference and _is_c1s(candidate):
            reference[key] = candidate
    return reference


def _inherited_shift(
    region: XPSRegion, regions: list[XPSRegion], manual_shifts: dict[str, float] | None,
) -> ChargeShift | None:
    """同一来源文件、同一位置的其他剖析循环的校准：优先它们的手动值，其次可靠的 C1s；没有可沿用的返回 None。"""
    family = _cycle_family(region)
    if family is None:
        return None
    reference = _c1s_of_each_sample(regions)
    for other, member in _first_member_of_each_sample(regions).items():
        if _cycle_family(member) != family:
            continue
        if manual_shifts is not None and other in manual_shifts:
            return ChargeShift(float(manual_shifts[other]), source="沿用同位置的手动荷电校准")
        inherited, _ = _charge_shift(reference.get(other))
        if inherited is not None:
            cycle = member.meta.get("cycle_index")
            return ChargeShift(inherited, source=f"沿用同位置剖析循环 {cycle + 1}的 C1s 校准")
    return None


def resolved_shift(
    region: XPSRegion, regions: list[XPSRegion], manual_shifts: dict[str, float] | None = None,
) -> ChargeShift:
    """有效荷电位移：手动 › 本组 C1s › 同一位置其他剖析循环（的手动值或 C1s）› 不校准。"""
    key = sample_key(region)
    if manual_shifts is not None and key in manual_shifts:
        return ChargeShift(float(manual_shifts[key]), source="手动荷电校准")
    shift, reason = _charge_shift(_c1s_of_each_sample(regions).get(key))
    if shift is not None:
        return ChargeShift(shift, source=reason)
    inherited = _inherited_shift(region, regions, manual_shifts)
    return inherited if inherited is not None else _unresolved_shift(reason)
