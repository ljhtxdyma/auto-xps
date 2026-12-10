"""参考混合可辨识性诊断测试：几何性质、真实参考库数值锁定、边界与说明文本。

变异测试约定（仓库质量门 ``--mutate``）：引擎只把 ``AssertionError`` 计为
击杀；``pytest.raises`` 未抛出、``pytest.fail`` 以及以其他异常类型泄漏的
失败，都会被判为"基础设施错误"并**中止整轮**变异。因此本文件的正向与
负向调用一律经过 ``measure`` / ``note`` / ``rejected`` 辅助，把一切异常
收敛为断言。
"""
import re
from pathlib import Path

import numpy as np
import pytest

from autoxps.core.identifiability import (
    IdentifiabilityReport,
    identifiability_note,
    measure_identifiability,
)
from contracts import call

ROOT = Path(__file__).resolve().parents[1]


def _call(function, *args):
    """调用并把任何异常转为断言失败（保持断言通道）。"""
    try:
        return function(*args)
    except Exception as exc:  # noqa: BLE001 —— 测试辅助：任何失败都转断言
        assert False, f"合法调用抛出 {type(exc).__name__}: {exc}"


def measure(matrix, names):
    """正向调用：合法输入必须返回结构完整的多相报告。"""
    report = _call(measure_identifiability, matrix, names)
    assert isinstance(report, IdentifiabilityReport)
    assert report.n_phases == len(names)
    if len(names) >= 2:
        assert report.most_redundant_pair is not None, "多相库必须给出最相似参考对"
        assert report.weakest_phases is not None, "多相库必须给出最弱可辨识方向"
    return report


def note(report, family):
    return _call(identifiability_note, report, family)


def _direction_pair(text):
    """说明里"最弱可辨识方向主要涉及：X 与 Y"中的"X 与 Y"；该行缺失时断言失败。"""
    marker = "最弱可辨识方向主要涉及："
    assert marker in text, f"多相库的说明缺少最弱可辨识方向：{text!r}"
    return text.split(marker)[1].split("。")[0]


def rejected(matrix, names, match):
    """负向调用：必须以 ValueError 拒绝，且错误信息点明原因。"""
    error = None
    try:
        measure_identifiability(matrix, names)
    except Exception as exc:  # noqa: BLE001 —— 测试辅助：任何失败都转断言
        error = exc
    assert error is not None, "非法输入被放行"
    assert type(error) is ValueError, (
        f"应以 ValueError 拒绝，实际为 {type(error).__name__}: {error}")
    assert re.search(match, str(error)), (
        f"错误信息应含 {match!r}，实际为 {str(error)!r}")


def _library(folder: str):
    from autoxps.knowledge.library import ReferenceLibrary

    lib = call(ReferenceLibrary.load, ROOT / "data" / folder)
    return lib.matrix(), list(lib.phase_names)


def _gauss(centre, width, size=80):
    x = np.arange(size, dtype=float)
    return np.exp(-((x - centre) / width) ** 2)


# ---------- 几何性质 ----------

def test_orthogonal_references_are_perfectly_identifiable():
    # 单位阵：秩满、条件数 1。去均值后 one-hot 两两 Pearson 恒为 -1/(n-1)=-0.5，
    # 这是数学事实而非冗余——关键是没有任何一对接近 ±1
    report = measure(np.eye(3), ["a", "b", "c"])
    assert report.n_phases == 3 and report.rank == 3
    assert report.condition_number == pytest.approx(1.0)
    assert report.most_redundant_pair.correlation == pytest.approx(-0.5)


def test_collinear_pair_is_reported_as_most_redundant():
    # 相 b = 2 × 相 a（峰值归一后完全相同）→ 相关 1，秩亏，条件数 inf
    a = np.array([0.0, 1.0, 3.0, 1.0, 0.0])
    matrix = np.vstack([a, 2 * a, np.array([3.0, 1.0, 0.0, 1.0, 3.0])])
    report = measure(matrix, ["a", "b", "c"])
    assert report.rank == 2
    assert report.condition_number == float("inf")
    pair = report.most_redundant_pair
    assert (pair.phase_a, pair.phase_b) == ("a", "b")
    assert pair.correlation == pytest.approx(1.0)
    assert set(report.weakest_phases) == {"a", "b"}
    assert report.weakest_pairwise_correlation == pytest.approx(1.0)


def test_most_redundant_breaks_ties_by_phase_order():
    """相关并列时取遍历顺序最前的一对；差异超过容差时取更大的一对。

    重复参考谱之间、仅两个能量点时所有对的相关在数学上相等，数值上相差
    约 1e-16；严格比较会被舍入噪声带去选不同的对。
    """
    from autoxps.core import identifiability as mod

    names = ["a", "b", "c"]
    shape_only = np.ones((3, 2))  # _most_redundant 只用它的行数

    def pair(corr):
        result, _ = _call(mod._most_redundant, shape_only, names, np.array(corr))
        assert result is not None, "多相库必须给出最相似参考对"
        return result.phase_a, result.phase_b

    tied = pair([[1.0, 0.2, 0.9],
                 [0.2, 1.0, 0.9 + 5e-13],
                 [0.9, 0.9 + 5e-13, 1.0]])
    assert tied == ("a", "c"), "相差 5e-13 属并列，应取最前一对"
    distinct = pair([[1.0, 0.2, 0.9],
                     [0.2, 1.0, 0.9 + 2e-12],
                     [0.9, 0.9 + 2e-12, 1.0]])
    assert distinct == ("b", "c"), "相差 2e-12 超出容差，应取更大的一对"
    # 负相关按模比较：-0.95 比 0.9 更冗余
    negative = pair([[1.0, 0.9, -0.95],
                     [0.9, 1.0, 0.3],
                     [-0.95, 0.3, 1.0]])
    assert negative == ("a", "c")


def test_condition_number_ordering_matches_redundancy():
    # 越相似的参考，条件数越大（三行保持线性无关：第三行用独立随机向量）
    rng = np.random.default_rng(0)
    base, other, third = rng.normal(size=(3, 200))
    near = np.vstack([base, base + 0.5 * other, third])
    far = np.vstack([base, base + 5.0 * other, third])
    r_near = measure(near, ["x", "y", "z"])
    r_far = measure(far, ["x", "y", "z"])
    assert r_near.rank == r_far.rank == 3
    assert r_near.condition_number > r_far.condition_number
    assert abs(r_near.most_redundant_pair.correlation) > abs(r_far.most_redundant_pair.correlation)
    assert (r_near.most_redundant_pair.phase_a, r_near.most_redundant_pair.phase_b) == ("x", "y")


def test_single_phase_and_invalid_inputs():
    report = measure(np.ones((1, 5)), ["only"])
    assert report.n_phases == 1 and report.rank == 1
    assert report.condition_number == 1.0, "单相库只有一个奇异值，条件数为 1"
    assert report.most_redundant_pair is None and report.weakest_phases is None
    assert report.weakest_pairwise_correlation is None
    # 形状守卫：零行、零列、一维、三维 —— 全部必须是 ValueError("nonempty")，
    # 不能是后续 np.max / SVD 抛出的 AxisError 或 IndexError
    for bad in (np.zeros((0, 5)), np.zeros((2, 0)), np.ones(5), np.ones((2, 2, 2))):
        rejected(bad, ["a", "b"], "nonempty")
    # 单能量点（1 列）是合法形状：SVD 只有一个奇异值，多出的相没有唯一系数，
    # 属于秩亏——条件数必须是 inf 而不是有误导性的 1.0
    single = measure(np.array([[0.5], [1.0]]), ["a", "b"])
    assert single.rank == 1 and single.condition_number == float("inf")
    assert set(single.weakest_phases) == {"a", "b"}
    rejected(np.eye(2), ["a"], "length")
    rejected(np.eye(2), ["a", "a"], "unique")
    rejected(np.array([[1.0, np.nan]]), ["a"], "finite")
    rejected(np.array([[1.0, np.inf]]), ["a"], "finite")
    # 反向：形状与相名都合法时不得被任何守卫误拒
    assert measure(np.eye(2), ["a", "b"]).n_phases == 2


def test_row_count_uses_rows_not_columns():
    """相数取行数，与能量点数无关；宽矩阵与高矩阵都必须以行数为相数。"""
    matrix = np.vstack([_gauss(10, 3, 37), _gauss(30, 3, 37)])  # 2 行 × 37 列
    report = measure(matrix, ["p", "q"])
    assert report.n_phases == 2 and report.rank == 2
    assert set(report.weakest_phases) == {"p", "q"}
    tall = measure(matrix.T, [f"r{i}" for i in range(37)])  # 37 行 × 2 列
    assert tall.n_phases == 37 and tall.rank == 2, "37 条二维谱只能张成 2 维"
    assert tall.condition_number == float("inf"), "能量点少于相数时相分数不唯一"
    assert "秩亏" in note(tall, "T")
    # 只有两个能量点时任意两行都完全相关（并列）：取最前一对
    pair = tall.most_redundant_pair
    assert (pair.phase_a, pair.phase_b) == ("r0", "r1")
    assert abs(pair.correlation) == pytest.approx(1.0)


def test_correlation_is_true_pearson_with_demeaning():
    """相关必须是去均值的 Pearson，而不是未中心化的内积。

    两谱共享大基线且峰位错开时，真实 Pearson 为负；未去均值的内积会被
    基线主导而接近 +1——只有正确去均值才能给出负值。
    """
    x = np.linspace(0, 10, 200)
    a = 5.0 + np.exp(-((x - 3) / 0.8) ** 2)
    b = 5.0 + np.exp(-((x - 7) / 0.8) ** 2)
    report = measure(np.vstack([a, b]), ["a", "b"])
    expected = float(np.corrcoef(a, b)[0, 1])
    assert expected < 0, "测试前提：真实 Pearson 应为负"
    assert report.most_redundant_pair.correlation == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize("flat_index", [0, 1, 2])
def test_constant_row_has_zero_correlation_with_every_phase(flat_index):
    """常数行（零方差）与任何行的 Pearson 恒为 0，且绝不会被选为最相似对
    ——与它在库中的位置无关。"""
    peak, dip = _gauss(20, 5, 60), _gauss(45, 5, 60)
    rows = [peak, dip]
    rows.insert(flat_index, np.full(60, 3.0))
    names = ["peak", "dip"]
    names.insert(flat_index, "flat")
    report = measure(np.vstack(rows), names)
    pair = report.most_redundant_pair
    assert {pair.phase_a, pair.phase_b} == {"peak", "dip"}
    assert pair.correlation == pytest.approx(float(np.corrcoef(peak, dip)[0, 1]), abs=1e-12)
    assert np.isfinite(report.weakest_pairwise_correlation)
    assert report.rank == 3


def test_pairwise_correlations_match_numpy_and_zero_constant_rows():
    from autoxps.core import identifiability as mod

    rows = np.vstack([_gauss(20, 5), np.full(80, 2.0), _gauss(60, 5),
                      5.0 - 3.0 * _gauss(30, 9)])
    corr = _call(mod._pairwise_correlations, rows)
    live = [0, 2, 3]
    assert corr[np.ix_(live, live)] == pytest.approx(np.corrcoef(rows[live]), abs=1e-12)
    assert np.all(corr[1, :] == 0.0) and np.all(corr[:, 1] == 0.0)
    assert corr == pytest.approx(corr.T, abs=1e-12)


def test_correlation_of_separated_peaks_is_far_from_one():
    a, b = _gauss(20, 5, 60), _gauss(40, 5, 60)
    corr = measure(np.vstack([a, b]), ["a", "b"]).most_redundant_pair.correlation
    assert abs(corr) <= 1.0, "相关是 Pearson，模不超过 1"
    assert abs(corr) < 0.5, "两个错开的峰不可能近乎相同"
    assert corr == pytest.approx(float(np.corrcoef(a, b)[0, 1]), abs=1e-12)


def test_condition_number_is_ratio_of_extreme_singular_values():
    """条件数 = 峰值归一后 最大/最小 奇异值，不是次小值、次大值或其他组合。"""
    matrix = np.vstack([_gauss(30, 5), _gauss(31, 5), _gauss(110, 5),
                        _gauss(110, 5) + 0.02 * _gauss(118, 9)])
    names = ["A", "B", "C", "D"]
    report = measure(matrix, names)
    assert report.rank == 4, "测试前提：满秩，条件数有限"
    values = matrix / np.max(np.abs(matrix), axis=1, keepdims=True)
    s = np.linalg.svd(values, compute_uv=False)
    expected = s[0] / s[-1]
    assert expected - s[0] / s[-2] > 1.0, "测试前提：最小与次小奇异值可区分"
    assert expected - s[1] / s[-1] > 1.0, "测试前提：最大与次大奇异值可区分"
    assert report.condition_number == pytest.approx(expected, rel=1e-10)


def test_narrow_peaks_with_norm_below_one_still_correlate():
    """峰很窄时去均值后的范数小于 1：不能被当成零方差行而置零。"""
    a, b = _gauss(20, 0.4), _gauss(20, 1.0)  # 同中心、不同宽度
    assert np.linalg.norm(a - a.mean()) < 1.0 < np.linalg.norm(b - b.mean()), "测试前提：a 窄、b 宽"
    report = measure(np.vstack([a, b]), ["a", "b"])
    assert report.rank == 2
    assert report.most_redundant_pair.correlation > 0.5
    assert report.most_redundant_pair.correlation == pytest.approx(
        float(np.corrcoef(a, b)[0, 1]), abs=1e-10)


def test_weakest_phases_follow_left_singular_vector_loadings():
    """最弱方向 = 最小奇异值的左奇异向量中 |载荷| 最大的两相，按载荷降序。

    四相中三相线性相关（秩亏）：零空间向量的四个载荷互不相等，"最弱"与
    "次弱"方向涉及不同的相——这样取错奇异向量、取错降序位置都会暴露。
    """
    base, other = _gauss(40, 15, 160), _gauss(60, 15, 160)
    mix = 0.6 * base + 0.8 * other
    mix = mix / mix.max()  # 峰值归一后仍与 base、other 线性相关
    matrix = np.vstack([base, mix, other, _gauss(10, 3, 160)])
    names = ["base", "mix", "other", "spike"]
    report = measure(matrix, names)
    assert report.rank == 3, "测试前提：base/mix/other 线性相关"

    # 独立计算（直接用 numpy）：峰值归一后最小奇异值的左奇异向量载荷
    values = matrix / np.max(np.abs(matrix), axis=1, keepdims=True)
    u, _, _ = np.linalg.svd(values, full_matrices=False)
    loadings = np.abs(u[:, -1])
    assert len({round(v, 6) for v in loadings}) == 4, "测试前提：四个载荷互不相等"
    expected = tuple(names[i] for i in np.argsort(-loadings, kind="stable")[:2])
    second = {names[i] for i in np.argsort(-np.abs(u[:, -2]), kind="stable")[:2]}
    assert set(expected) != second, "测试前提：次弱方向涉及不同的相"

    assert report.weakest_phases == expected


def test_weakest_direction_reads_last_column_and_lists_larger_loading_first():
    """直接给定左奇异向量矩阵：只读最后一列（最小奇异值），载荷大者在前，
    载荷并列时序号小的相在前。"""
    from autoxps.core import identifiability as mod

    tied = np.array([[0.7071067811865475, 0.7071067811865475],
                     [0.7071067811865475, -0.7071067811865475]])
    assert _call(mod._weakest_direction, tied, ["a", "b"]) == ("a", "b")
    distinct = np.array([[0.9, 0.1, 0.3],
                        [0.1, 0.9, -0.2],
                        [0.3, -0.1, 0.93]])  # 最后一列：c > a > b
    assert _call(mod._weakest_direction, distinct, ["a", "b", "c"]) == ("c", "a")


# ---------- 真实参考库数值锁定（公开仓库自带参考谱） ----------

@pytest.mark.parametrize("folder,phases,max_cond", [
    ("references", 3, 25.0),          # Co2p ≈ 17.8
    ("references-cu2p", 3, 20.0),     # Cu2p ≈ 11.2
    ("references-fe2p", 4, 70.0),     # Fe2p ≈ 52.2（氧化物近乎共线）
])
def test_real_reference_libraries(folder, phases, max_cond):
    matrix, names = _library(folder)
    report = measure(matrix, names)
    assert report.n_phases == phases and report.rank == phases
    assert 1.0 < report.condition_number < max_cond


def test_fe_oxides_are_the_least_identifiable_family():
    """科学事实锁定：Fe 氧化物参考谱近乎共线——这是标样失败的根因。"""
    fe = measure(*_library("references-fe2p"))
    co = measure(*_library("references"))
    cu = measure(*_library("references-cu2p"))
    assert fe.condition_number > co.condition_number > cu.condition_number
    pair = fe.most_redundant_pair
    assert (pair.phase_a, pair.phase_b) == ("Fe3O4", "FeO")
    assert pair.correlation > 0.98
    # 最弱方向（左奇异向量）载荷：实测 Fe3O4 0.748 / FeO 0.628，按载荷降序
    assert fe.weakest_phases == ("Fe3O4", "FeO")
    assert fe.weakest_pairwise_correlation == pytest.approx(pair.correlation)


# ---------- 说明文本 ----------

def test_single_phase_note_states_no_pairwise_problem():
    text = note(measure(np.ones((1, 5)), ["only"]), "Co2p")
    assert text == "Co2p 参考库仅含单一相，不存在相间可辨识性问题。"


def test_two_phase_note_still_describes_pair_and_direction():
    """恰好 2 相不是"单一相"：说明必须给出相似对与最弱方向。"""
    report = measure(np.vstack([_gauss(30, 6), _gauss(31, 6)]), ["a", "b"])
    assert report.n_phases == 2 and report.rank == 2
    text = note(report, "Test")
    assert "仅含单一相" not in text
    assert "2 相" in text
    assert "最相似参考对：a 与 b（" in text
    assert _direction_pair(text) in ("a 与 b", "b 与 a"), "最弱方向必须点名两个不同的相"


def test_note_lists_pair_and_direction_for_multi_phase():
    matrix = np.vstack([_gauss(20, 5), _gauss(23, 5), _gauss(60, 5)])
    report = measure(matrix, ["alpha", "beta", "gamma"])
    text = note(report, "Test")
    assert text.startswith("Test 参考库可辨识性（描述性，非通过判据）：3 相，秩 3，条件数 ")
    assert "最相似参考对：alpha 与 beta（" in text
    assert _direction_pair(text) in ("alpha 与 beta", "beta 与 alpha"), "最弱方向必须点名两个不同的相"
    assert "秩亏" not in text
    assert "非通过判据" in text


def test_rank_deficiency_warning_only_when_deficient():
    """秩亏警告只在真秩亏时出现。"""
    full = note(measure(np.vstack([_gauss(20, 5), _gauss(60, 5)]), ["a", "c"]), "T")
    assert "秩亏" not in full
    deficient_report = measure(np.vstack([_gauss(20, 5), 2 * _gauss(20, 5), _gauss(60, 5)]),
                               ["a", "a2", "c"])
    assert deficient_report.rank < deficient_report.n_phases
    assert "秩亏" in note(deficient_report, "T")


def test_fe_note_names_both_weakest_phases():
    fe = measure(*_library("references-fe2p"))
    text = note(fe, "Fe2p")
    assert _direction_pair(text) == "Fe3O4 与 FeO"
    assert "条件数" in text and "非通过判据" in text


# ---------- 接入 analysis_notes（用户可见） ----------

@pytest.mark.parametrize("phases,family", [
    (["Co metal", "CoO", "Co3O4"], "Co2p"),
    (["Co3O4", "Co metal", "CoO"], "Co2p"),            # 顺序无关
    (["Cu metal", "Cu2O", "CuO"], "Cu2p"),
    (["Fe metal", "Fe2O3", "Fe3O4", "FeO"], "Fe2p"),
    (["FeO", "Fe metal", "Fe3O4", "Fe2O3"], "Fe2p"),   # 顺序无关
])
def test_every_family_matches_regardless_of_phase_order(phases, family):
    """回归：Co 曾因手写排序元组键序笔误而返回 None——三族都必须匹配。"""
    from autoxps.core.results import identifiability_note_for_phases

    text = _call(identifiability_note_for_phases, phases)
    assert text is not None and text.startswith(f"{family} 参考库可辨识性")
    assert f"{family} 参考库可辨识性（描述性，非通过判据）：{len(phases)} 相" in text


def test_unmatched_or_missing_library_returns_none(monkeypatch):
    from autoxps.core import results

    assert call(results.identifiability_note_for_phases, []) is None
    assert call(results.identifiability_note_for_phases, ["Unknown phase"]) is None
    # 参考库目录缺失时静默返回 None，不抛异常
    monkeypatch.setattr(results, "_IDENTIFIABILITY_BY_PHASES",
                        {("X",): ("X2p", "references-does-not-exist")})
    assert _call(results.identifiability_note_for_phases, ["X"]) is None


def test_analysis_notes_include_identifiability_for_fe():
    from autoxps.core.results import analysis_notes

    result = {"phases": ["Fe metal", "Fe2O3", "Fe3O4", "FeO"],
              "fractions": None, "std": [], "refined": None}
    notes = _call(analysis_notes, result)
    assert "Fe2p 参考库可辨识性" in notes and "Fe3O4 与 FeO" in notes
    # 说明必须保持描述性，不出现通过/失败判据
    assert "非通过判据" in notes


@pytest.mark.parametrize("failure", [
    ValueError("boom"), np.linalg.LinAlgError("svd"), TypeError("bad operand"),
    IndexError("out of range"), KeyError("missing column"), OSError("unreadable"),
])
def test_identifiability_note_never_breaks_host_flow(monkeypatch, failure):
    """诊断不得拖垮主流程：测量或说明生成的任何异常都只让该说明缺席。"""
    from autoxps.core import results

    phases = ["Fe metal", "Fe2O3", "Fe3O4", "FeO"]

    def raise_failure(*args):
        raise failure

    monkeypatch.setattr("autoxps.core.identifiability.measure_identifiability", raise_failure)
    assert _call(results.identifiability_note_for_phases, phases) is None
    notes = _call(results.analysis_notes,
                  {"phases": phases, "fractions": None, "std": [], "refined": None})
    assert "参考谱混合系数" in notes and "可辨识性" not in notes
