"""教材知识库态表的多栏解析（合成内容，不读取任何知识库文件，可在公开克隆里运行）。

一张化学态表可以把几个轨道的结合能栏并排写（3d、3p、2p 各一栏），也可以把同一轨道的两类化合物排成两半。
每一栏结合能各成一组：化学态取同一行里它左边最近的化学态栏，标准偏差栏属于它左边最近的数值栏，
俄歇参数栏归它栏名里写明的那个轨道。栏名只有本元素的轨道记号和单位 eV 时（如 ``Xx3d_5/2 /eV``），
这一栏也是结合能栏。
"""
from operator import getitem

import numpy as np
import pytest

from autoxps.core.model import XPSRegion
from autoxps.identify.engine import identify_all
from autoxps.knowledge.textbook import TextbookKB, parse_textbook
from contracts import call

MULTI_ORBITAL = (
    "### 基本信息\n| 元素谱峰 | Xx2p、Xx3d、Xx3p |\n"
    "### 化学态（合成数据）\n"
    "| 化学态 | Xx3d_5/2 结合能/eV | 标准偏差/±eV | Xx3p_3/2 结合能/eV | 标准偏差/±eV | Xx2p_3/2 结合能/eV |\n"
    "| --- | --- | --- | --- | --- | --- |\n"
    "| 甲 | 30.0 | 0.3 | 120.0 | 0.6 | 900.0 |\n"
    "| 乙 | 31.0 | 0.4 | — | — | 901.0 |\n"
)

OWN_DEVIATIONS = (
    "### 化学态（合成数据）\n"
    "| 化学态 | Xx2p3/2结合能/eV | 标准偏差/±eV | 结合能Xx3p/eV | 标准偏差/±eV |\n"
    "| --- | --- | --- | --- | --- |\n"
    "| 甲 | 500.0 | 0.4 | 40.0 | 0.9 |\n"
    "| 乙 | 501.0 | 0.5 | 41.0 | — |\n"
    "| 丙 | 502.0 | — | 42.0 | 0.7 |\n"
)


def element(tmp_path, body: str):
    """把一段合成的知识库正文（元素 Xx 的小节）写进临时文件再解析，取出 Xx 的条目。"""
    path = tmp_path / "book.md"
    call(path.write_text, "## 试 Xx\n" + body, encoding="utf-8")
    return call(getitem, call(parse_textbook, path), "Xx")


def tables(tmp_path, body: str):
    return call(getattr, call(element, tmp_path, body), "tables")


def read(states):
    """每个化学态的（名字、结合能、标准偏差）。"""
    return [(s.name, s.be, s.be_sigma) for s in states]


def test_each_binding_energy_column_of_a_table_forms_its_own_table(tmp_path):
    """并排写的几个轨道各成一张表，按栏名里的轨道记号归属；化学态名取同一行里最靠左的化学态栏。"""
    parsed = call(tables, tmp_path, MULTI_ORBITAL)
    assert set(parsed) == {"Xx3d", "Xx3p", "Xx2p"}
    assert read(call(getitem, parsed, "Xx3d")) == [("甲", 30.0, 0.3), ("乙", 31.0, 0.4)]
    assert read(call(getitem, parsed, "Xx3p")) == [("甲", 120.0, 0.6)]
    assert read(call(getitem, parsed, "Xx2p")) == [("甲", 900.0, None), ("乙", 901.0, None)]


def test_a_deviation_column_belongs_to_the_binding_energy_column_on_its_left(tmp_path):
    """标准偏差栏属于它左边最近的结合能栏：后面轨道的偏差不再写进前面轨道的化学态。
    某一栏的偏差缺值（短横线）时保持为空，不借用别的栏的。"""
    parsed = call(tables, tmp_path, OWN_DEVIATIONS)
    assert read(call(getitem, parsed, "Xx2p")) == [("甲", 500.0, 0.4), ("乙", 501.0, 0.5), ("丙", 502.0, None)]
    assert read(call(getitem, parsed, "Xx3p")) == [("甲", 40.0, 0.9), ("乙", 41.0, None), ("丙", 42.0, 0.7)]


def test_two_halves_of_the_same_orbital_in_one_table_are_one_table(tmp_path):
    """同一轨道的两半（各有自己的化学态栏）合成一张表：先左半、后右半，偏差各归各的；没有数值的小标题行不成化学态。"""
    parsed = call(tables, tmp_path, (
        "### 化学态（合成数据）\n"
        "| 化学态 | 结合能 Xx2p_3/2/eV | 标准偏差/±eV | 化学态 | 结合能 Xx2p_3/2/eV | 标准偏差/±eV |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| 甲类 | 丙类 |  |  |  |  |\n"
        "| 甲 | 100.0 | 0.1 | 丙 | 104.0 | 0.3 |\n"
        "| 乙 | 101.0 | 0.2 | 丁 | 105.0 | 0.4 |\n"
    ))
    assert set(parsed) == {"Xx2p"}
    assert read(call(getitem, parsed, "Xx2p")) == [
        ("甲", 100.0, 0.1), ("乙", 101.0, 0.2), ("丙", 104.0, 0.3), ("丁", 105.0, 0.4),
    ]


def test_a_column_named_by_the_orbital_alone_with_its_unit_is_a_binding_energy_column(tmp_path):
    """栏名只有本元素的轨道记号（可带自旋轨道分量的下标）和单位 eV 时，这一栏是该轨道的结合能，没有“结合能”字样也算；
    能量差一类的栏不这样算，仍作为其余列原样保留。"""
    parsed = call(tables, tmp_path, (
        "### 化学态（合成数据）\n"
        "| 化学态 | Xx3d_5/2 /eV | Xx2p_3/2/eV | Xx3p_3/2/eV |\n| --- | --- | --- | --- |\n"
        "| 甲 | 30.0 | 900.0 | 120.0 |\n"
        "### 结合能与自旋轨道分裂（合成数据）\n"
        "| 化学态 | Xx2p_1/2-Xx2p_3/2 能量差/eV | Xx2p_3/2 结合能/eV | 标准偏差/±eV |\n| --- | --- | --- | --- |\n"
        "| 乙 | 12.0 | 901.0 | 0.5 |\n"
    ))
    assert set(parsed) == {"Xx3d", "Xx2p", "Xx3p"}
    assert read(call(getitem, parsed, "Xx3d")) == [("甲", 30.0, None)]
    assert read(call(getitem, parsed, "Xx3p")) == [("甲", 120.0, None)]
    assert read(call(getitem, parsed, "Xx2p")) == [("甲", 900.0, None), ("乙", 901.0, 0.5)]
    second = call(getitem, call(getitem, parsed, "Xx2p"), 1)
    assert second.extra == {"Xx2p_1/2-Xx2p_3/2 能量差/eV": "12.0"}


def test_the_auger_parameter_belongs_to_the_orbital_it_names_and_the_auger_energy_to_every_orbital(tmp_path):
    """俄歇参数按某个芯能级定义，只归它栏名里写明的那个轨道；俄歇动能是化学态自己的性质，每个轨道都读。
    俄歇跃迁的记号里可以带下划线（L_3M_45M_45 与 L3M45M45 同义）。"""
    parsed = call(tables, tmp_path, (
        "### 化学态（合成数据）\n"
        "| 化学态 | Xx3d_5/2/eV | Xx2p_3/2/eV | Xx2p_3/2-Xx LMM 俄歇参数/eV | 标准偏差/±eV | XxL_3M_45M_45/eV |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| 甲 | 30.0 | 900.0 | 1900.0 | 0.2 | 1000.0 |\n"
    ))
    three_d = call(getitem, call(getitem, parsed, "Xx3d"), 0)
    two_p = call(getitem, call(getitem, parsed, "Xx2p"), 0)
    assert three_d.auger_ke == pytest.approx(1000.0) and three_d.auger_param is None
    assert two_p.auger_ke == pytest.approx(1000.0)
    assert two_p.auger_param == pytest.approx(1900.0) and two_p.param_sigma == pytest.approx(0.2)
    assert three_d.extra == {} and two_p.extra == {}


def test_an_auger_parameter_column_that_names_no_orbital_belongs_to_the_first_table(tmp_path):
    """俄歇参数栏没写轨道时归第一栏结合能那张表，不外借给后面的轨道。"""
    parsed = call(tables, tmp_path, (
        "### 化学态（合成数据）\n"
        "| 化学态 | Xx3d 结合能/eV | 俄歇参数/eV | Xx3p 结合能/eV |\n| --- | --- | --- | --- |\n"
        "| 甲 | 30.0 | 1100.0 | 120.0 |\n"
    ))
    assert set(parsed) == {"Xx3d", "Xx3p"}
    assert call(getattr, call(getitem, call(getitem, parsed, "Xx3d"), 0), "auger_param") == pytest.approx(1100.0)
    assert call(getattr, call(getitem, call(getitem, parsed, "Xx3p"), 0), "auger_param") is None


def test_cross_check_rows_of_a_multi_column_table_reach_every_table(tmp_path):
    """没有结合能数值的交叉峰注释行挂到每个轨道表里上一个化学态上。"""
    parsed = call(tables, tmp_path, (
        "### 化学态（合成数据）\n"
        "| 化学态 | Xx3d 结合能/eV | Xx2p 结合能/eV |\n| --- | --- | --- |\n"
        "| 甲 | 30.0 | 900.0 |\n"
        "| O1s@甲=(500.0±0.5)eV | — | — |\n"
    ))
    for orbital in ("Xx3d", "Xx2p"):
        checks = [(c.region, c.be, c.sigma) for s in call(getitem, parsed, orbital) for c in s.cross_checks]
        assert checks == [("O1s", 500.0, 0.5)]


def test_a_later_binding_energy_column_that_names_no_orbital_is_left_out(tmp_path):
    """第二栏往后的结合能栏没写轨道时，不知道它属于哪个轨道：不解析；第一栏仍按表的归属解析。"""
    parsed = call(tables, tmp_path, (
        "### 化学态（合成数据）\n"
        "| 化学态 | Xx3d 结合能/eV | 结合能/eV |\n| --- | --- | --- |\n"
        "| 甲 | 30.0 | 120.0 |\n"
    ))
    assert set(parsed) == {"Xx3d"}
    assert read(call(getitem, parsed, "Xx3d")) == [("甲", 30.0, None)]


def test_only_a_deviation_column_right_after_a_value_column_is_a_deviation(tmp_path):
    """标准偏差栏前面得先有数值栏：排在任何数值栏之前的标准偏差栏，和后面的其余列（哪怕里面是数字）都不改动化学态的偏差，
    只作为其余列原样保留。"""
    parsed = call(tables, tmp_path, (
        "### 化学态（合成数据）\n"
        "| 化学态 | 标准偏差/±eV | Xx3d 结合能/eV | 标准偏差/±eV | 半峰宽/eV |\n| --- | --- | --- | --- | --- |\n"
        "| 甲 | 9.9 | 30.0 | 0.3 | 1.2 |\n"
    ))
    assert read(call(getitem, parsed, "Xx3d")) == [("甲", 30.0, 0.3)]
    assert call(getitem, call(getitem, parsed, "Xx3d"), 0).extra == {"标准偏差/±eV": "9.9", "半峰宽/eV": "1.2"}


def test_a_table_whose_only_column_is_not_a_binding_energy_adds_no_states_and_raises_nothing(tmp_path):
    """只有一栏、这一栏又不是结合能的表（例如排成表格的注意事项）不含化学态数据：不添化学态，也不抛异常。
    此前这样的表让整份知识库加载时抛 IndexError。"""
    trial = call(element, tmp_path, (
        "### 基本信息\n| 元素谱峰 | Xx2p |\n"
        "### 注意事项\n| 事项 |\n| --- |\n| 内容甲 |\n| 内容乙 |\n"
    ))
    assert call(getattr, trial, "states") == []


def test_a_table_whose_heads_name_no_state_column_takes_the_first_column_as_the_state(tmp_path):
    """表头没有“化学态”字样的栏时（例如第一栏写的是“化合物”），化学态名取第 1 栏，各栏结合能照常成表。"""
    parsed = call(tables, tmp_path, (
        "### 化学态（合成数据）\n"
        "| 化合物 | Xx3d 结合能/eV | Xx2p 结合能/eV |\n| --- | --- | --- |\n"
        "| 甲 | 30.0 | 900.0 |\n"
    ))
    assert set(parsed) == {"Xx3d", "Xx2p"}
    assert read(call(getitem, parsed, "Xx3d")) == [("甲", 30.0, None)]
    assert read(call(getitem, parsed, "Xx2p")) == [("甲", 900.0, None)]


def test_a_row_shorter_than_its_header_reads_the_missing_cells_as_empty(tmp_path):
    """数据行比表头短（末尾的空单元格省略）时，缺的单元格按空单元格读：不抛异常，也不把别的栏的值挪过来。"""
    parsed = call(tables, tmp_path, (
        "### 化学态（合成数据）\n"
        "| 化学态 | Xx3d 结合能/eV | 标准偏差/±eV | Xx2p 结合能/eV |\n| --- | --- | --- | --- |\n"
        "| 甲 | 30.0 |\n"
        "| 乙 | 31.0 | 0.2 | 900.0 |\n"
    ))
    assert read(call(getitem, parsed, "Xx3d")) == [("甲", 30.0, None), ("乙", 31.0, 0.2)]
    assert read(call(getitem, parsed, "Xx2p")) == [("乙", 900.0, None)]


def test_a_binding_energy_column_before_the_state_column_takes_the_first_state_column(tmp_path):
    """结合能栏排在化学态栏前面的表：左边没有化学态栏时，化学态名取表里第一个化学态栏。"""
    parsed = call(tables, tmp_path, (
        "### 化学态（合成数据）\n"
        "| Xx3d 结合能/eV | 化学态 | 标准偏差/±eV | Xx2p 结合能/eV |\n| --- | --- | --- | --- |\n"
        "| 30.0 | 甲 | 0.3 | 900.0 |\n"
        "| 31.0 | 乙 | — | 901.0 |\n"
    ))
    assert set(parsed) == {"Xx3d", "Xx2p"}
    assert read(call(getitem, parsed, "Xx3d")) == [("甲", 30.0, 0.3), ("乙", 31.0, None)]
    assert read(call(getitem, parsed, "Xx2p")) == [("甲", 900.0, None), ("乙", 901.0, None)]


def test_a_table_whose_header_names_no_binding_energy_is_filed_by_its_title_and_never_by_a_later_column(tmp_path):
    """表头里没有任何一栏被认作结合能栏（既没有“结合能”字样，也没有“轨道记号 /eV”的栏名）时，结合能照旧取自第 2 栏；
    表按标题里的记号归，标题没有记号时退回元素的第一个主峰。后面栏里出现的轨道记号不作数。"""
    parsed = call(tables, tmp_path, (
        "### 基本信息\n| 元素谱峰 | Xx2p、Xx3d、Xx3p |\n"
        "### Xx3d 化学态（合成数据）\n"
        "| 化学态 | 能量 (eV) | 参见 Xx3p |\n| --- | --- | --- |\n| 甲 | 30.0 | x |\n"
        "### 表 2 Xx（合成数据）\n"
        "| 化学态 | 能量 (eV) | 参见 Xx3p |\n| --- | --- | --- |\n| 乙 | 900.0 | x |\n"
    ))
    assert set(parsed) == {"Xx3d", "Xx2p"}
    assert read(call(getitem, parsed, "Xx3d")) == [("甲", 30.0, None)]  # 标题里的记号
    assert read(call(getitem, parsed, "Xx2p")) == [("乙", 900.0, None)]  # 标题没有记号：第一个主峰


def test_a_region_is_scored_against_the_table_of_its_own_orbital(tmp_path):
    """几个轨道并排的表：Xx2p 谱按 Xx2p 那一栏的参考值打分。"""
    path = tmp_path / "book.md"
    call(path.write_text, "## 试 Xx\n" + MULTI_ORBITAL, encoding="utf-8")
    kb = call(TextbookKB, call(parse_textbook, path))
    grid = np.arange(895., 906.001, .05)
    region = call(XPSRegion, "Xx2p", grid, 10. + 1000. * np.exp(-((grid - 900.) / .4) ** 2))
    report = call(getitem, call(identify_all, [region], kb), 0)
    assert call(getattr, report, "orbital") == "Xx2p"
    assert [a.state for a in call(getattr, report, "assignments")] == ["甲"]
    assert call(getattr, call(getattr, report, "best"), "be_ref") == pytest.approx(900.0)
