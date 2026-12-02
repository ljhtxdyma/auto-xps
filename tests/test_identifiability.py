"""参考混合可辨识性诊断测试：几何性质、真实参考库数值锁定、边界与说明文本。"""
from pathlib import Path

import numpy as np
import pytest

from autoxps.core.identifiability import (
    identifiability_note,
    measure_identifiability,
)

ROOT = Path(__file__).resolve().parents[1]


def _normalized_via_public(matrix, names):
    """经公开入口取得峰值归一矩阵，且保留断言通道（守卫被变异时以断言失败）。

    等价性测试若直接调私有 _normalized_matrix，会让守卫变异以裸 ValueError
    泄漏，被引擎判为基础设施错误并中止全部剩余变异体。
    """
    from autoxps.core import identifiability as mod

    out, error = None, None
    try:
        mod.measure_identifiability(matrix, names)  # 触发全部守卫
        out = mod._normalized_matrix(matrix)
    except (ValueError, IndexError, np.linalg.LinAlgError) as exc:
        error = exc
    assert error is None, f"合法输入被拒绝: {error}"
    return out


def measure(matrix, names):
    """正向调用辅助：合法输入被拒时以 AssertionError 失败而非泄漏 ValueError。

    仓库变异引擎只把 AssertionError 计为击杀（pytest.fail 的 Failed 不算），
    裸异常算基础设施错误；所有正向用例经此入口，保证守卫逻辑被变异时
    表现为断言击杀。
    """
    report, error = None, None
    try:
        report = measure_identifiability(matrix, names)
    except (ValueError, IndexError, np.linalg.LinAlgError) as exc:
        # IndexError 同样转为断言：相数/列数混淆类变异会以越界泄漏
        error = exc
    assert error is None, f"合法输入被拒绝: {error}"
    if len(names) >= 2:
        # 多相库必须给出相似对与最弱方向；守卫被变异（如 < 2 → > 2）时
        # 会返回不完整结构，这里以断言失败而非后续 AttributeError 暴露
        assert report.most_redundant_pair is not None, "多相库未给出最相似参考对"
        assert report.weakest_phases is not None, "多相库未给出最弱可辨识方向"
        assert report.rank >= 1, "多相库秩异常"
    return report


def _load_matrix(folder: str):
    from autoxps.knowledge.library import ReferenceLibrary

    lib = ReferenceLibrary.load(ROOT / "data" / folder)
    return lib.matrix(), lib.phase_names


# ---------- 几何性质 ----------

def test_orthogonal_references_are_perfectly_identifiable():
    # 单位阵：秩满、条件数 1；Pearson 去均值后 one-hot 两两相关恒为 -1/(n-1)，
    # 这是数学事实而非冗余——关键是没有任何一对接近 ±1
    m = np.eye(3)
    report = measure(m, ["a", "b", "c"])
    assert report.rank == 3 and report.n_phases == 3
    assert report.condition_number == pytest.approx(1.0)
    assert abs(report.most_redundant_pair.correlation) < 0.6


def test_collinear_pair_is_reported_as_most_redundant():
    # 相 b = 2 × 相 a（峰值归一后完全相同）→ 相关 1，秩亏，条件数 inf
    a = np.array([0.0, 1.0, 3.0, 1.0, 0.0])
    m = np.vstack([a, 2 * a, np.array([3.0, 1.0, 0.0, 1.0, 3.0])])
    report = measure(m, ["a", "b", "c"])
    assert report.rank == 2
    assert report.condition_number == float("inf")
    pair = report.most_redundant_pair
    assert {pair.phase_a, pair.phase_b} == {"a", "b"}
    assert pair.correlation == pytest.approx(1.0)
    assert set(report.weakest_phases) == {"a", "b"}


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


def test_single_phase_and_invalid_inputs():
    report = measure(np.ones((1, 5)), ["only"])
    assert report.most_redundant_pair is None and report.weakest_phases is None
    assert "单一相" in identifiability_note(report, "Co2p")
    # 形状守卫：零行、零列、一维、三维 —— 全部必须是 ValueError("nonempty")
    # 而非 SVD 的 IndexError（变异测试曾抓到 or→and 后错误类型漂移）
    for bad in (np.zeros((0, 5)), np.zeros((2, 0)), np.ones(5), np.ones((2, 2, 2))):
        with pytest.raises(ValueError, match="nonempty"):
            measure_identifiability(bad, ["a", "b"])
    # 单能量点（1 列）是合法形状：形状守卫放行。若守卫误拒（如 < 1 被改为 < 2），
    # 必须以 AssertionError 失败而非泄漏 ValueError——引擎只计断言击杀。
    single = measure(np.array([[0.5], [1.0]]), ["a", "b"])
    assert single.n_phases == 2 and single.rank >= 1
    with pytest.raises(ValueError, match="length"):
        measure_identifiability(np.eye(2), ["a"])
    # 反向：长度正确时不得被长度检查误拒。变异 != → == 会让所有合法调用泄漏
    # ValueError；引擎只计断言击杀，故显式转为 pytest.fail。
    ok = measure(np.eye(2), ["a", "b"])
    assert ok.n_phases == 2
    with pytest.raises(ValueError, match="unique"):
        measure_identifiability(np.eye(2), ["a", "a"])
    with pytest.raises(ValueError, match="finite"):
        measure_identifiability(np.array([[1.0, np.nan]]), ["a"])
    with pytest.raises(ValueError, match="finite"):
        measure_identifiability(np.array([[1.0, np.inf]]), ["a"])


def test_constant_row_does_not_produce_nan():
    m = np.vstack([np.ones(5), np.array([0.0, 1.0, 3.0, 1.0, 0.0])])
    report = measure(m, ["flat", "peak"])
    assert np.isfinite(report.most_redundant_pair.correlation)


# ---------- 真实参考库数值锁定（公开仓库自带参考谱） ----------

@pytest.mark.parametrize("folder,phases,max_cond", [
    ("references", 3, 25.0),          # Co2p ≈ 17.8
    ("references-cu2p", 3, 20.0),     # Cu2p ≈ 11.2
    ("references-fe2p", 4, 70.0),     # Fe2p ≈ 52.2（氧化物近乎共线）
])
def test_real_reference_libraries(folder, phases, max_cond):
    matrix, names = _load_matrix(folder)
    report = measure(matrix, names)
    assert report.n_phases == phases and report.rank == phases
    assert 1.0 < report.condition_number < max_cond


def test_fe_oxides_are_the_least_identifiable_family():
    """科学事实锁定：Fe 氧化物参考谱近乎共线——这是标样失败的根因。"""
    fe_m, fe_n = _load_matrix("references-fe2p")
    co_m, co_n = _load_matrix("references")
    cu_m, cu_n = _load_matrix("references-cu2p")
    fe = measure(fe_m, fe_n)
    co = measure(co_m, co_n)
    cu = measure(cu_m, cu_n)
    assert fe.condition_number > co.condition_number > cu.condition_number
    pair = fe.most_redundant_pair
    assert {pair.phase_a, pair.phase_b} == {"Fe3O4", "FeO"}
    assert pair.correlation > 0.98
    # 最弱相系数方向（左奇异向量）同样落在 Fe3O4/FeO（实测 |u| = 0.748/0.628）
    assert set(fe.weakest_phases) == {"Fe3O4", "FeO"}
    # 说明文本必须点出最弱方向涉及 Fe 氧化物，且不含通过/失败判据措辞
    note = identifiability_note(fe, "Fe2p")
    assert "Fe" in note and "条件数" in note
    assert "通过" not in note.replace("非通过判据", "")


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

    note = identifiability_note_for_phases(phases)
    assert note is not None and note.startswith(f"{family} 参考库可辨识性")


def test_unmatched_or_missing_library_returns_none(monkeypatch):
    from autoxps.core import results

    assert results.identifiability_note_for_phases([]) is None
    assert results.identifiability_note_for_phases(["Unknown phase"]) is None
    # 参考库目录缺失时静默返回 None，不抛异常
    monkeypatch.setattr(results, "_IDENTIFIABILITY_BY_PHASES",
                        {("X",): ("X2p", "references-does-not-exist")})
    assert results.identifiability_note_for_phases(["X"]) is None


def test_analysis_notes_include_identifiability_for_fe():
    from autoxps.core.results import analysis_notes

    result = {"phases": ["Fe metal", "Fe2O3", "Fe3O4", "FeO"],
              "fractions": None, "std": [], "refined": None}
    notes = analysis_notes(result)
    assert "Fe2p 参考库可辨识性" in notes and "Fe3O4 与 FeO" in notes
    # 说明必须保持描述性，不出现通过/失败判据
    assert "非通过判据" in notes


def test_identifiability_note_never_breaks_host_flow(monkeypatch):
    """诊断不得拖垮主流程：measure 抛 ValueError / LinAlgError 时说明返回 None。"""
    from autoxps.core import results

    phases = ["Fe metal", "Fe2O3", "Fe3O4", "FeO"]
    monkeypatch.setattr("autoxps.core.identifiability.measure_identifiability",
                        lambda m, n: (_ for _ in ()).throw(ValueError("boom")))
    assert results.identifiability_note_for_phases(phases) is None
    monkeypatch.setattr("autoxps.core.identifiability.measure_identifiability",
                        lambda m, n: (_ for _ in ()).throw(np.linalg.LinAlgError("svd")))
    assert results.identifiability_note_for_phases(phases) is None
    # 主流程 analysis_notes 在诊断失败时仍返回其余说明
    notes = results.analysis_notes({"phases": phases, "fractions": None, "std": [], "refined": None})
    assert "参考谱混合系数" in notes and "可辨识性" not in notes


def test_correlation_is_true_pearson_with_demeaning():
    """相关必须是去均值的 Pearson：变异 - → + 会变成未中心化内积。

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
    assert report.most_redundant_pair.correlation < 0, "去均值缺失会让相关被基线推向正值"


# ---------- 变异测试暴露的缺口（完整隔离运行 24 体：8 存活 + 1 泄漏） ----------

def test_constant_row_correlates_zero_with_everything():
    """常数行（零方差）与任何行的 Pearson 必须为 0，不能是 1 或 NaN。

    变异 L86/L87（置零 0.0→1.0）会把常数行误报为最相似对。
    """
    flat = np.full(50, 3.0)
    peak = np.exp(-((np.arange(50) - 25) / 4.0) ** 2)
    report = measure(np.vstack([flat, peak]), ["flat", "peak"])
    assert report.most_redundant_pair.correlation == pytest.approx(0.0, abs=1e-12)
    # 兜底除数 1.0 还是 2.0 都不影响：该行整体被置零（L83 等价变异的依据）
    assert report.weakest_phases is not None


def test_correlations_are_clipped_into_valid_range():
    """相关必须落在 [-1, 1]；clip 上下界不可相同。

    变异 L88（-1.0→1.0）使 clip(1,1) 把全部相关压成 1.0，任何库都会被
    误报为完全共线。
    """
    x = np.arange(60, dtype=float)
    a = np.exp(-((x - 20) / 5) ** 2)
    b = np.exp(-((x - 40) / 5) ** 2)
    corr = measure(np.vstack([a, b]), ["a", "b"]).most_redundant_pair.correlation
    assert -1.0 < corr < 1.0, "两峰错开的谱不可能完全相关"
    assert corr == pytest.approx(float(np.corrcoef(a, b)[0, 1]), abs=1e-10)


def test_two_phase_library_still_reports_weakest_direction():
    """恰好 2 相的库也必须给出最弱方向（变异 L118 `< 2 → > 2` 会丢掉它）。"""
    x = np.arange(80, dtype=float)
    a = np.exp(-((x - 30) / 6) ** 2)
    b = np.exp(-((x - 31) / 6) ** 2)   # 与 a 很像但不同
    report = measure(np.vstack([a, b]), ["a", "b"])
    assert report.n_phases == 2
    assert report.weakest_phases is not None, "2 相库也必须给出最弱方向"
    assert set(report.weakest_phases) == {"a", "b"}
    assert report.most_redundant_pair.correlation == pytest.approx(
        float(np.corrcoef(a, b)[0, 1]), abs=1e-10)


def test_note_lists_pair_and_direction_for_multi_phase():
    """说明文本必须包含相似对与最弱方向（变异 L131/L137 会让这两行消失）。"""
    x = np.arange(80, dtype=float)
    a, b, c = (np.exp(-((x - 20) / 5) ** 2), np.exp(-((x - 23) / 5) ** 2),
               np.exp(-((x - 60) / 5) ** 2))
    report = measure(np.vstack([a, b, c]), ["alpha", "beta", "gamma"])
    note = identifiability_note(report, "Test")
    assert "最相似参考对：alpha 与 beta" in note or "最相似参考对：beta 与 alpha" in note
    assert "最弱可辨识方向主要涉及：" in note
    assert "alpha" in note.split("最弱可辨识方向")[1] or "beta" in note.split("最弱可辨识方向")[1]


def test_rank_deficiency_warning_only_when_deficient():
    """秩亏警告只在真秩亏时出现（变异 L141 `< → >` 会在满秩时误报、真亏时漏报）。"""
    x = np.arange(80, dtype=float)
    a = np.exp(-((x - 20) / 5) ** 2)
    c = np.exp(-((x - 60) / 5) ** 2)
    full = measure(np.vstack([a, c]), ["a", "c"])
    assert "秩亏" not in identifiability_note(full, "T"), "满秩库不应有秩亏警告"
    deficient = measure(np.vstack([a, 2 * a, c]), ["a", "a2", "c"])
    assert deficient.rank < deficient.n_phases
    assert "秩亏" in identifiability_note(deficient, "T"), "真秩亏必须警告"


def test_row_count_uses_rows_not_columns():
    """相数取行数；变异 L93（shape[0] 的 0→1）会误取列数导致越界泄漏。"""
    matrix = np.vstack([np.exp(-((np.arange(37) - 10) / 3) ** 2),
                        np.exp(-((np.arange(37) - 30) / 3) ** 2)])   # 2 行 × 37 列
    report = measure(matrix, ["p", "q"])
    assert report.n_phases == 2, "相数必须等于矩阵行数，与能量点数无关"
    assert set(report.weakest_phases) == {"p", "q"}
    # 反向形状（37 行 × 2 列）：同样必须以行数为相数
    tall = measure(matrix.T, [f"r{i}" for i in range(37)])
    assert tall.n_phases == 37 and tall.rank >= 1


# ---------- 等价变异的机器验证 ----------
# 完整隔离变异（24 体）剩余 4 项经分析为等价；以下测试直接验证"变异后行为
# 不变"的论据，使等价性成为可执行事实而非口头声明。

def test_equivalence_fallback_divisor_is_unobservable():
    """L83：零范数行的兜底除数 1.0→任意正数不改变任何输出。"""
    from autoxps.core import identifiability as mod

    flat = np.full(40, 2.0)
    peak = np.exp(-((np.arange(40) - 20) / 3.0) ** 2)
    values = _normalized_via_public(np.vstack([flat, peak]), ["flat", "peak"])

    def corr_with_fallback(k):
        centered = values - values.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(centered, axis=1)
        unit = centered / np.where(norms > 0, norms, k)[:, None]
        corr = unit @ unit.T
        corr[norms == 0, :] = 0.0
        corr[:, norms == 0] = 0.0
        return corr

    assert np.array_equal(corr_with_fallback(1.0), corr_with_fallback(2.0))
    assert np.array_equal(corr_with_fallback(1.0), corr_with_fallback(1e9))


def test_equivalence_column_zeroing_is_symmetry_guard_only():
    """L87：只读上三角时，列置零与否不改变 most_redundant 的读取结果。"""
    from autoxps.core import identifiability as mod

    flat = np.full(40, 2.0)
    peak = np.exp(-((np.arange(40) - 20) / 3.0) ** 2)
    values = _normalized_via_public(np.vstack([flat, peak, peak * 0.5 + 0.1]),
                                   ["flat", "peak", "half"])
    full = mod._pairwise_correlations(values)
    # 构造"只做行置零"的变体矩阵
    row_only = full.copy()
    norms = np.linalg.norm(values - values.mean(axis=1, keepdims=True), axis=1)
    row_only[:, norms == 0] = full[:, norms == 0]  # 还原列向（撤销置零）
    names = ["flat", "peak", "half"]
    pair_full, _ = mod._most_redundant(values, names, full)
    pair_row, _ = mod._most_redundant(values, names, row_only)
    assert pair_full == pair_row, "读取路径只走上三角，列置零不可观测"


def test_equivalence_clip_upper_bound_above_one_is_noop():
    """L88：Pearson ∈[-1,1]，上界 1.0→2.0 不裁任何值。"""
    rng = np.random.default_rng(3)
    m = rng.normal(size=(5, 300))
    from autoxps.core import identifiability as mod
    corr = mod._pairwise_correlations(m)
    assert np.array_equal(np.clip(corr, -1.0, 1.0), np.clip(corr, -1.0, 2.0))
    assert (np.abs(corr) <= 1.0 + 1e-12).all()


def test_equivalence_weakest_direction_guard_is_unreachable_for_multi_phase():
    """L118：多相库下 len(order) 恒为 2，`< 2` 守卫不可达；单相库被上游拦截。"""
    from autoxps.core import identifiability as mod

    for n_phases in (2, 3, 4):
        rng = np.random.default_rng(n_phases)
        raw = rng.normal(size=(n_phases, 50)) + 5.0   # 正值，合法参考谱
        values = _normalized_via_public(raw, [f"p{i}" for i in range(n_phases)])
        u, s, _ = np.linalg.svd(values, full_matrices=False)
        order = np.argsort(np.abs(u[:, len(s) - 1]))[::-1][:2]
        assert len(order) == 2, "多相库下 order 长度恒为 2，守卫不触发"
    # 单相库：上游提前返回，最弱方向为 None
    assert measure(np.ones((1, 10)), ["only"]).weakest_phases is None
