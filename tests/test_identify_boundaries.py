"""识别引擎里不依赖知识库数据的取值约定：峰匹配容差、平滑核、局部极大窗口、俄歇谱配对与轨道表匹配。"""
from operator import getitem

import numpy as np
import pytest

from autoxps.core.model import XPSRegion
from autoxps.identify.engine import (
    _auger_region, _formula_elements, _has_reference_peak, _local_maxima, _match_orbital,
    find_peaks, net_counts,
)
from autoxps.knowledge.textbook import ChemicalState, ElementKB
from contracts import call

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
