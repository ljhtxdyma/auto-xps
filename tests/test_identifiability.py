"""参考混合可辨识性诊断测试：几何性质、真实参考库数值锁定、边界与说明文本。"""
from pathlib import Path

import numpy as np
import pytest

from autoxps.core.identifiability import (
    identifiability_note,
    measure_identifiability,
)

ROOT = Path(__file__).resolve().parents[1]


def measure(matrix, names):
    """正向调用辅助：合法输入被拒时以 AssertionError 失败而非泄漏 ValueError。

    仓库变异引擎只把 AssertionError 计为击杀（pytest.fail 的 Failed 不算），
    裸异常算基础设施错误；所有正向用例经此入口，保证守卫逻辑被变异时
    表现为断言击杀。
    """
    report, error = None, None
    try:
        report = measure_identifiability(matrix, names)
    except ValueError as exc:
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
