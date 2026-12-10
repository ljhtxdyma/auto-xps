"""教材知识库解析器测试（真实 135 表文件）。"""
from pathlib import Path

import pytest

from operator import getitem

from autoxps.knowledge.textbook import DEFAULT_KB, TextbookKB, parse_textbook
from contracts import call

KB_PATH = Path(__file__).parents[1] / "data" / "knowledge" / "元素XPS知识库.md"


@pytest.fixture(scope="module")
def kb():
    assert KB_PATH.exists() or DEFAULT_KB.exists()
    return call(TextbookKB.load, KB_PATH if KB_PATH.exists() else DEFAULT_KB)


def test_parses_all_elements(kb):
    assert len(kb.elements) == 67  # 验证报告：67 个元素
    for sym in ("Li", "Cu", "Zn", "P", "U", "Fe", "C"):
        assert sym in kb.elements


def test_cu_table_spot_values(kb):
    cu = call(getitem, kb.elements, "Cu")
    assert cu.z == 29
    assert "Pr3d" in cu.overlapping
    assert cu.notes  # 分峰方法/注意事项文本
    states = {s.name: s for s in call(getitem, cu.tables, "Cu2p")}
    cu0 = call(getitem, states, "Cu(0)")
    assert cu0.be == pytest.approx(932.63)
    assert cu0.be_sigma == pytest.approx(0.21)
    assert cu0.auger_ke == pytest.approx(918.60)
    assert cu0.auger_param == pytest.approx(1851.24)
    assert cu0.param_sigma == pytest.approx(0.16)
    cu2o = call(getitem, states, "Cu2O")
    assert cu2o.be == pytest.approx(932.43)
    assert cu2o.auger_param == pytest.approx(1849.17)
    assert cu2o.param_sigma == pytest.approx(0.32)


def test_li_cross_checks(kb):
    li = call(getitem, kb.elements, "Li")
    states = {s.name: s for s in call(getitem, li.tables, "Li1s")}
    assert call(getitem, states, "Li").be == pytest.approx(52.5)
    li2o = call(getitem, states, "Li_2O")
    assert li2o.be == pytest.approx(55.6)
    o_check = call(next, (c for c in li2o.cross_checks if c.region == "O1s"))
    assert o_check.be == pytest.approx(528.5)
    assert o_check.sigma == pytest.approx(0.5)


def test_u_valence_column(kb):
    u = call(getitem, kb.elements, "U")
    states = {s.name: s for s in u.tables.get("U4f", [])}
    uo2 = call(getitem, states, "UO2")
    assert uo2.valence == "IV"
    assert uo2.be == pytest.approx(380.0)


def test_zn_auger_columns_and_range(kb):
    zn = call(getitem, kb.elements, "Zn")
    states = {s.name: s for s in call(getitem, zn.tables, "Zn2p")}
    zno = call(getitem, states, "ZnO")
    assert zno.be == pytest.approx(1021.00)
    assert zno.be_sigma == pytest.approx(0.04)
    assert zno.auger_ke == pytest.approx(988.5)
    assert zno.auger_param == pytest.approx(2010.4)
    beryl = call(getitem, states, "锌铍氧化物(Zinc Beryllium Oxide)")
    assert beryl.auger_param == pytest.approx(2010.05, abs=0.01)  # 2010.0~2010.1
    assert beryl.param_sigma == pytest.approx(0.05)


def test_p_has_two_orbital_tables(kb):
    p = call(getitem, kb.elements, "P")
    assert set(p.tables) == {"P2p", "P2s"}
    p2p = {s.name: s for s in call(getitem, p.tables, "P2p")}
    assert call(getitem, p2p, "P").be == pytest.approx(130.2)
    # 交叉峰注释行（范围型 a~b）
    po = call(getitem, p2p, "PO(C6H5)3")
    assert any(c.region == "O1s" for c in po.cross_checks)
    li_state = call(getitem, p2p, "Li3PO4膜层")
    assert li_state.be == pytest.approx(133.275, abs=0.001)  # 133.20~133.35
    assert li_state.be_sigma == pytest.approx(0.075, abs=0.001)
    assert any(c.region.startswith("Li1s") for c in li_state.cross_checks)


def test_find_by_region(kb):
    assert call(getattr, call(kb.find_by_region, "Cu2p"), "symbol") == "Cu"
    assert call(getattr, call(kb.find_by_region, "P4·Cu2p"), "symbol") == "Cu"
    assert call(getattr, call(kb.find_by_region, "O1s"), "symbol") == "O"
    assert call(getattr, call(kb.find_by_region, "ZnLM2"), "symbol") == "Zn"
    assert call(kb.find_by_region, "XPS Survey") is None
    assert call(kb.find_by_region, "日志") is None


def test_parse_basic_table_bad_atomic_number():
    """原子序数非数值时安全跳过，z 保持 None。"""
    from autoxps.knowledge.textbook import ElementKB, _parse_basic_table

    element = call(ElementKB, symbol="Xx", name_zh="试")
    rows = [
        ["原子序数", "N/A"],
        ["元素谱峰", "Xx1s"],
        ["重合谱峰", ""],
        ["其他注意事项", "测试"],
    ]
    call(_parse_basic_table, rows, element)
    assert element.z is None
    assert element.main_peaks == "Xx1s"
    assert call(getitem, element.notes, "其他注意事项") == "测试"


def test_column_role_and_table_parsing_kill_batch():
    """列名分派与状态表解析杀灭批：sigma 列、缺列回退、短行补空、@ 行语义。"""
    from autoxps.knowledge.textbook import (
        ElementKB,
        _column_role,
        _parse_state_table,
    )

    assert call(_column_role, "标准偏差/±eV") == "sigma?"
    assert call(_column_role, "±eV") == "sigma?"
    assert call(_column_role, "修正俄歇参数α'/eV") == "param"  # 参数判在俄歇之前
    assert call(_column_role, "Zn LMM动能/eV") == "auger"
    assert call(_column_role, "其他") == "extra"

    header = ["化学态", "Cu2p_3/2 结合能/eV", "标准偏差/±eV"]
    el = call(ElementKB, symbol="Cu", name_zh="铜", main_peaks="Cu2p")
    call(_parse_state_table,
        [["CuO", "933.57", "0.39"], ["CuBr", "932.27"]], header, el, "Cu2p"
    )
    states = {s.name: s for s in call(getitem, el.tables, "Cu2p")}
    assert call(getitem, states, "CuO").be_sigma == pytest.approx(0.39)
    assert call(getitem, states, "CuBr").be_sigma is None  # 短行补空

    # 无"化学态"表头 → 状态列回退第 0 列
    el2 = call(ElementKB, symbol="Cu", name_zh="铜", main_peaks="Cu2p")
    call(_parse_state_table, [["CuO", "933.57"]], ["Phase", "BE/eV"], el2, "Cu2p")
    assert call(getattr, call(getitem, call(getitem, el2.tables, "Cu2p"), 0), "name") == "CuO"
    # 无"结合能"表头 → BE 列回退第 1 列
    el3 = call(ElementKB, symbol="Cu", name_zh="铜", main_peaks="Cu2p")
    call(_parse_state_table, [["CuO", "933.57"]], ["化学态", "E"], el3, "Cu2p")
    assert call(getattr, call(getitem, call(getitem, el3.tables, "Cu2p"), 0), "be") == pytest.approx(933.57)
    # 带有效 BE 的 @ 行：按状态解析、不挂交叉峰
    el4 = call(ElementKB, symbol="Cu", name_zh="铜", main_peaks="Cu2p")
    call(_parse_state_table,
        [["Cu2O@O1s(528.5±0.5)eV", "932.43", "0.24"]], header, el4, "Cu2p"
    )
    s = call(getitem, call(getitem, el4.tables, "Cu2p"), 0)
    assert s.be == pytest.approx(932.43)
    assert s.cross_checks == []
    # 多余列有表头但值为空 → 不入 extra
    el5 = call(ElementKB, symbol="Cu", name_zh="铜", main_peaks="Cu2p")
    call(_parse_state_table,
        [["CuO", "933.57", "0.39", ""]],
        ["化学态", "Cu2p_3/2 结合能/eV", "标准偏差/±eV", "备注"],
        el5, "Cu2p",
    )
    assert call(getattr, call(getitem, call(getitem, el5.tables, "Cu2p"), 0), "extra") == {}


def test_element_chinese_name(kb):
    assert call(getitem, kb.elements, "Cu").name_zh == "铜"  # 符号/中文名不互换


def test_cross_check_range_midpoint_exact(kb):
    p2p = {s.name: s for s in call(getitem, call(getitem, kb.elements, "P").tables, "P2p")}
    o = call(next, (c for c in call(getitem, p2p, "PO(C6H5)3").cross_checks if c.region == "O1s"))
    assert o.be == pytest.approx(531.0, abs=0.01)  # 530.9~531.1 → 中点
    assert o.sigma == pytest.approx(0.1, abs=0.01)


def test_textbook_kill_batch_round3():
    """杀灭批第三轮：多余列有值入 extra、三列键值行仍解析。"""
    from autoxps.knowledge.textbook import ElementKB, _parse_basic_table, _parse_state_table

    el = call(ElementKB, symbol="Cu", name_zh="铜", main_peaks="Cu2p")
    call(_parse_state_table,
        [["CuO", "933.57", "0.39", "红色"]],
        ["化学态", "Cu2p_3/2 结合能/eV", "标准偏差/±eV", "备注"],
        el, "Cu2p",
    )
    assert call(getattr, call(getitem, call(getitem, el.tables, "Cu2p"), 0), "extra") == {"备注": "红色"}

    el2 = call(ElementKB, symbol="Cu", name_zh="铜", main_peaks="Cu2p")
    # 只有一列的行（合并单元格丢了值）跳过，不影响后面的键值行
    call(_parse_basic_table, [["备注"], ["其他注意事项", "内容", "多余列"]], el2)
    assert call(getitem, el2.notes, "其他注意事项") == "内容"


@pytest.mark.parametrize("text", ["", "前言\n普通正文", "## 无效章节标题\n### 基本信息\n| 元素谱峰 | Cu2p |", "## 铜 Cu\n### 空表\n普通正文"])
def test_parser_ignores_empty_and_invalid_sections(tmp_path, text):
    path = tmp_path / "book.md"
    path.write_text(text, encoding="utf-8")
    assert call(parse_textbook, path) == {}


def test_parser_keeps_sections_separate_and_flushes_eof(tmp_path):
    path = tmp_path / "book.md"
    path.write_text(
        "前言\n## 铜 Cu\n正文不会变成表格\n"
        "### 基本信息\n| 元素谱峰 | Cu2p |\n| 原子序数 | 29 |\n"
        "### 空表\n### Cu2p 化学态\n"
        "| 化学态 | 结合能/eV |\n| --- | --- |\n| CuO | 933.57 |\n说明\n"
        "## 无效标题\n### 基本信息\n| 元素谱峰 | Bad1s |\n"
        "## 铁 Fe\n### 基本信息\n| 元素谱峰 | Fe2p |\n"
        "### Fe2p 化学态\n| 化学态 | 结合能/eV |\n| FeO | 709.5 |",
        encoding="utf-8",
    )
    elements = call(parse_textbook, path)
    assert set(elements) == {"Cu", "Fe"}
    assert call(getitem, elements, "Cu").z == 29
    assert call(getitem, elements, "Cu").main_peaks == "Cu2p"
    assert [(s.name, s.be) for s in call(getitem, elements, "Cu").states] == [("CuO", 933.57)]
    assert call(getitem, elements, "Fe").main_peaks == "Fe2p"
    assert [(s.name, s.be) for s in call(getitem, elements, "Fe").states] == [("FeO", 709.5)]


def test_parser_retains_state_table_without_basic_info(tmp_path):
    path = tmp_path / "book.md"
    path.write_text("## 铜 Cu\n### Cu2p 化学态\n| 化学态 | 结合能/eV |\n| CuO | 933.57 |", encoding="utf-8")
    copper = call(getitem, call(parse_textbook, path), "Cu")
    assert copper.main_peaks == ""
    assert call(getattr, call(getitem, call(getitem, copper.tables, "Cu2p"), 0), "name") == "CuO"


def test_state_table_whose_title_names_only_the_element_is_filed_under_the_orbital_of_its_header(tmp_path):
    """标题只写了元素名、表头的第一列结合能写着轨道：表归到表头里的轨道，不退回元素的第一个主峰。
    否则主峰不止一个的元素会归错——本机知识库里 Ge 的化学态表（Ge3d）会被归到 Ge2p。
    表里后面的 Ge2p 栏不决定这张表的归属，它自己另成一张 Ge2p 表。"""
    path = tmp_path / "book.md"
    path.write_text(
        "## 锗 Ge\n### 基本信息\n| 元素谱峰 | Ge2p、Ge3d、Ge3p |\n"
        "### 表 1 Ge（合成数据）\n"
        "| 化学态 | Ge3d_5/2 结合能/eV | 标准偏差/±eV | Ge2p_3/2 结合能/eV |\n| --- | --- | --- | --- |\n"
        "| 甲 | 30.0 | 0.3 | 900.0 |\n| 乙 | 31.5 | 0.3 | 901.5 |\n",
        encoding="utf-8",
    )
    tables = call(getitem, call(parse_textbook, path), "Ge").tables
    assert set(tables) == {"Ge3d", "Ge2p"}
    assert [s.be for s in call(getitem, tables, "Ge3d")] == [30.0, 31.5]
    assert [s.be for s in call(getitem, tables, "Ge2p")] == [900.0, 901.5]


def test_binding_energy_column_wins_over_the_title_and_the_first_main_peak_remains_the_last_resort(tmp_path):
    """每个化学态的结合能取自结合能一栏，所以表按这一栏写的轨道归属，标题与它不一致时也一样（本机知识库里 Eu 的化学态表
    标题写 Eu4d，结合能一栏却是 Eu3d）。这一栏没写轨道时取标题里的（记号不止一个时取第一个）；两处都没有时才退回第一个主峰；
    连主峰也没有的元素记在 main 下。"""
    path = tmp_path / "book.md"
    path.write_text(
        "## 锗 Ge\n### 基本信息\n| 元素谱峰 | Ge2p、Ge3d、Ge3p |\n"
        "### Ge2p 化学态\n| 化学态 | Ge3d_5/2 结合能/eV | 标准偏差/±eV |\n| --- | --- | --- |\n| 丙 | 30.0 | 0.3 |\n"
        "### 表 2 Ge（合成数据）\n| 化学态 | 结合能/eV |\n| --- | --- |\n| 丁 | 29.0 |\n"
        "### Ge3p、Ge3d 化学态（合成数据）\n| 化学态 | 结合能/eV |\n| --- | --- |\n| 戊 | 29.5 |\n"
        "### 表 3 Ge（合成数据）\n| 化学态 | 俄歇动能/eV | Ge3p_3/2 结合能/eV |\n| --- | --- | --- |\n| 辛 | 1200.0 | 120.5 |\n"
        "## 氪 Kr\n### 化学态\n| 化学态 | 结合能/eV |\n| --- | --- |\n| 己 | 100.0 |",
        encoding="utf-8",
    )
    elements = call(parse_textbook, path)
    tables = call(getitem, elements, "Ge").tables
    assert [s.name for s in call(getitem, tables, "Ge3d")] == ["丙"]  # 结合能一栏是 Ge3d 的那张；它的标题写的是 Ge2p，不按标题归
    assert [s.name for s in call(getitem, tables, "Ge2p")] == ["丁"]  # 结合能一栏和标题都没有记号：第一个主峰
    assert [s.name for s in call(getitem, tables, "Ge3p")] == ["戊", "辛"]  # 标题里取第一个记号；结合能一栏不在头两列时同样按它归
    assert call(getattr, call(getitem, call(getitem, tables, "Ge3d"), 0), "be") == 30.0
    assert call(getattr, call(getitem, call(getitem, tables, "Ge3p"), 1), "be") == 120.5
    kr_tables = call(getitem, elements, "Kr").tables
    assert [s.name for s in call(getitem, kr_tables, "main")] == ["己"]


def test_table_whose_heads_name_no_binding_energy_is_filed_under_the_orbital_of_its_second_column(tmp_path):
    """表头里没有“结合能”字样时，结合能照旧取自第 2 列，表也按这一栏写的轨道归属（本机知识库里 Ga 的化学态表是这样：
    标题依次列出 Ga2p、Ga3d、Ga3p，第 2 栏写的是 Ga3d_5/2）。后面的栏同样按各自写的轨道另成一张表。"""
    path = tmp_path / "book.md"
    path.write_text(
        "## 镓 Ga\n### 基本信息\n| 元素谱峰 | Ga2p、Ga3d、Ga3p |\n"
        "### 表 1 Ga2p、Ga3d、Ga3p（合成数据）\n"
        "| 化学态 | Ga3d_5/2 /eV | Ga2p_3/2 /eV |\n| --- | --- | --- |\n| 庚 | 19.0 | 1117.0 |\n",
        encoding="utf-8",
    )
    gallium = call(getitem, call(parse_textbook, path), "Ga")
    assert set(gallium.tables) == {"Ga3d", "Ga2p"}
    state = call(getitem, call(getitem, gallium.tables, "Ga3d"), 0)
    assert call(getattr, state, "name") == "庚" and call(getattr, state, "be") == 19.0
    assert [s.be for s in call(getitem, gallium.tables, "Ga2p")] == [1117.0]


def test_state_table_whose_header_lost_a_cell_still_parses(tmp_path):
    """表头只剩一格（例如转写时丢了一个分隔符）、数据行仍有两列：化学态照常读出，表按标题归，不抛异常。修复前就是这样，修复后保持。"""
    path = tmp_path / "book.md"
    path.write_text(
        "## 铜 Cu\n### 基本信息\n| 元素谱峰 | Cu2p |\n"
        "### Cu2p 化学态\n| 化学态 Cu2p_3/2 结合能/eV |\n| CuO | 933.57 |\n",
        encoding="utf-8",
    )
    copper = call(getitem, call(parse_textbook, path), "Cu")
    assert [(s.name, s.be) for s in copper.states] == [("CuO", 933.57)]
    assert set(copper.tables) == {"Cu2p"}
