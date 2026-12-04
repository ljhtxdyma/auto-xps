"""归属日志里的荷电校准说明：按位移依据分组的谱数与位移范围（不依赖知识库）。"""
from types import SimpleNamespace

from autoxps.gui.main_window import _calibration_log_line
from contracts import call


def report(calibration, shift):
    return SimpleNamespace(calibration=calibration, shift_applied=shift)


def test_one_basis_with_one_shift():
    """单样本数据：一句话说明依据、谱数与位移；位移为 0 的谱（按原轴）不算位移。"""
    reports = [report("C1s 吸附碳", -0.18), report("C1s 吸附碳", -0.18), report("未测 C1s", 0.)]
    line = call(_calibration_log_line, reports[:2] + [report("C1s 吸附碳", 0.)])
    assert line == "[金律] 荷电校准：按 C1s 吸附碳校准 3 条，位移 -0.18 eV"


def test_several_shifts_on_one_basis_give_the_range_and_the_count():
    """多样本数据各有各的位移：写出范围与个数，不再只报其中任意一个。"""
    reports = [report("C1s 吸附碳", 2.8), report("C1s 吸附碳", 5.05), report("C1s 吸附碳", -9.45), report("C1s 吸附碳", 0.)]
    line = call(_calibration_log_line, reports)
    assert line == "[金律] 荷电校准：按 C1s 吸附碳校准 4 条，位移 -9.45~+5.05 eV（共 3 个不同值）"


def test_every_basis_is_listed_with_its_spectra_in_a_fixed_order():
    """剖析数据：本循环的 C1s、沿用的同位置校准、未能校准、未测 C1s 各说各的；沿用校准的循环序号不拆开分组。"""
    reports = [
        report("未测 C1s", 0.),
        report("沿用同位置剖析循环 1的 C1s 校准", 2.8),
        report("C1s 吸附碳", 2.8),
        report("沿用同位置剖析循环 4的 C1s 校准", 2.8),
        report("未校准，保留原轴", 0.),
        report("沿用同位置的手动荷电校准", -0.7),
        report("手动荷电校准", -0.7),
    ]
    line = call(_calibration_log_line, reports)
    assert line == (
        "[金律] 荷电校准：按 C1s 吸附碳校准 1 条，位移 +2.80 eV"
        "；手动荷电校准 1 条，位移 -0.70 eV"
        "；沿用同位置剖析循环的校准 2 条，位移 +2.80 eV"
        "；沿用同位置剖析循环的手动校准 1 条，位移 -0.70 eV"
        "；未能校准，保留原轴（归属标为证据不足） 1 条"
        "；未测 C1s，未做荷电校准（保留原轴） 1 条"
    )


def test_nothing_is_written_without_a_known_basis():
    """报告不带位移依据（或依据认不出）时不写校准说明，而不是报错。"""
    reports = [SimpleNamespace(shift_applied=0.), report("", 0.), report("别的依据", 1.)]
    assert call(_calibration_log_line, reports) == ""
    assert call(_calibration_log_line, []) == ""
