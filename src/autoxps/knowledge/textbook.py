"""教材《X射线光电子能谱数据分析》第四章元素知识库的结构化加载。

知识库为逐元素 Markdown 表（基本信息 + 化学态归属，双引擎 OCR 核对版），
解析为可查询的对象模型，供化学态识别引擎做"金律"校验：

- 峰位归属：化学态 BE ± σ
- 俄歇判据：俄歇动能 ± σ、修正俄歇参数 α′ ± σ
- 跨元素确认：如判 Li₂O 必须同见 O1s@528.5±0.5
- 元素级注意事项：重合谱峰、分峰方法（G-L 比）、辐照与荷电提醒

文件格式容错（实测变体）：列名各异（俄歇谱峰/动能/参数）、范围值 a~b、
价态列（U）、交叉峰注释行（@...=(x±y)eV / @a~b eV）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from autoxps.paths import data_path

DEFAULT_KB = data_path("knowledge", "元素XPS知识库.md")

_ELEMENT_RE = re.compile(r"^(.+?)\s*([A-Z][a-z]?)\s*$")
_STATE_TABLE_RE = re.compile(r"^###\s+表.*?(基本信息|(?:不同)?化学态|结合能)")
_NUM_RANGE_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*[~～]\s*([0-9]+(?:\.[0-9]+)?)")
_NUM_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)")
_CROSS_RE = re.compile(
    r"([A-Z][a-z]?\d(?:\s?[psdf])?[_/0-9]*)\s*@\s*.*?"
    r"([0-9]+(?:\.[0-9]+)?)\s*(±|~|～)\s*([0-9]+(?:\.[0-9]+)?)"
)


@dataclass
class CrossCheck:
    """跨元素确认峰（金律）：判某化学态时另一轨道应出现的峰。"""

    region: str  # 如 "O1s"
    be: float
    sigma: float


@dataclass
class ChemicalState:
    name: str
    be: float | None = None
    be_sigma: float | None = None
    auger_ke: float | None = None  # 俄歇动能
    auger_sigma: float | None = None
    auger_param: float | None = None  # 修正俄歇参数 α′
    param_sigma: float | None = None
    valence: str | None = None  # 价态列（镧系/锕系）
    extra: dict[str, str] = field(default_factory=dict)  # 其余列原样保留
    cross_checks: list[CrossCheck] = field(default_factory=list)


@dataclass
class ElementKB:
    symbol: str
    name_zh: str
    z: int | None = None
    main_peaks: str = ""
    overlapping: str = ""  # 重合谱峰（原文）
    notes: dict[str, str] = field(default_factory=dict)  # 方法/注意事项
    tables: dict[str, list[ChemicalState]] = field(default_factory=dict)

    @property
    def orbitals(self) -> list[str]:
        return re.findall(r"[A-Z][a-z]?\d[spdf]", self.main_peaks)

    @property
    def states(self) -> list[ChemicalState]:
        return [s for states in self.tables.values() for s in states]


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _is_sep(line: str) -> bool:
    return bool(re.fullmatch(r"[\s|:-]+", line.strip()))


def _num(cell: str) -> tuple[float | None, float | None]:
    """解析数值单元格：单值 → (值, None)；范围 a~b → (中点, 半宽)；空/- → (None, None)。"""
    cell = cell.strip()
    if not cell or cell in {"-", "—", "–"}:
        return None, None
    m = _NUM_RANGE_RE.search(cell)
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
        return (lo + hi) / 2, abs(hi - lo) / 2
    m = _NUM_RE.search(cell)
    if m:
        return float(m.group(1)), None
    return None, None


_DIRECT_FIELDS = {"元素谱峰": "main_peaks", "重合谱峰": "overlapping"}


def _parse_basic_table(rows: list[list[str]], element: ElementKB) -> None:
    for row in rows:
        if len(row) < 2 or not row[1]:
            continue
        key, value = row[0], row[1]  # 容忍多余列（合并单元格伪差异）
        if key == "原子序数":
            element.z = _int_or_none(value)
        elif key in _DIRECT_FIELDS:
            setattr(element, _DIRECT_FIELDS[key], value)
        else:
            element.notes[key] = value


def _int_or_none(value: str) -> int | None:
    try:
        return int(float(value))
    except ValueError:
        return None


_ROLE_RULES = (
    (("化学态",), "state"),
    (("价态",), "valence"),
    (("俄歇参数", "α"), "param"),
    (("俄歇", "LMM", "KLL", "L3M"), "auger"),
    (("结合能",), "be"),
)


def _column_role(header: str) -> str:
    """单个列名 → 角色；规则按序先中先得，sigma 列由调用方绑定前一数值列。"""
    for keys, role in _ROLE_RULES:
        if any(k in header for k in keys):
            return role
    if "标准偏差" in header or header.strip() in {"±eV", "-"}:
        return "sigma?"
    return "extra"


def _classify_columns(header: list[str]) -> dict[int, str]:
    """列索引 → 角色；sigma 列绑定到其左侧最近的数值列。"""
    roles: dict[int, str] = {}
    last_numeric: str | None = None
    for i, h in enumerate(header):
        role = _column_role(h)
        if role == "sigma?":
            roles[i] = f"sigma_{last_numeric}" if last_numeric else "extra"
            continue
        if role in ("be", "auger", "param"):
            last_numeric = role
        roles[i] = role
    return roles


def _parse_state_table(
    rows: list[list[str]], header: list[str], element: ElementKB, orbital: str
) -> None:
    roles = _classify_columns(header)
    state_col = _col_of(roles, "state", 0)
    be_col = _col_of(roles, "be", 1)
    states = element.tables.setdefault(orbital, [])
    for row in rows:
        cells = row + [""] * max(0, len(header) - len(row))
        state_cell = cells[state_col]
        be_val = _num(cells[be_col])
        if be_val[0] is None and "@" in state_cell:
            _attach_cross_row(state_cell, states)
        elif be_val[0] is not None:
            states.append(_state_from_row(cells, header, roles, state_cell, be_val))


def _col_of(roles: dict[int, str], role: str, default: int) -> int:
    return next((i for i, r in roles.items() if r == role), default)


def _attach_cross_row(state_cell: str, states: list[ChemicalState]) -> None:
    """交叉峰注释行：``O1s@Li_2O=(528.5±0.5)eV`` 归属到上一状态。"""
    for m in _CROSS_RE.finditer(state_cell):
        if not states:
            continue
        lo, hi = float(m.group(2)), float(m.group(4))
        if m.group(3) == "±":
            be, sigma = lo, hi
        else:  # 范围 a~b → 中点 ± 半宽
            be, sigma = (lo + hi) / 2, abs(hi - lo) / 2
        states[-1].cross_checks.append(CrossCheck(m.group(1), be, sigma))


def _state_from_row(
    cells: list[str], header: list[str], roles: dict[int, str],
    state_cell: str, be_val: tuple[float | None, float | None],
) -> ChemicalState:
    """把一行数据组装成 ChemicalState。"""
    state = ChemicalState(name=state_cell, be=be_val[0], be_sigma=be_val[1])
    for i, role in roles.items():
        cell = cells[i] if i < len(cells) else ""
        head = header[i] if i < len(header) else ""
        _apply_cell(state, role, cell, head)
    return state


def _apply_cell(state: ChemicalState, role: str, cell: str, head: str) -> None:
    if role in ("auger", "param"):
        _apply_numeric_pair(state, role, _num(cell))
    elif role.startswith("sigma_"):
        _apply_sigma(state, role.removeprefix("sigma_"), _num(cell)[0])
    elif role == "valence":
        state.valence = cell or None
    elif role == "extra" and head and cell:
        state.extra[head] = cell


def _apply_numeric_pair(
    state: ChemicalState, role: str, value: tuple[float | None, float | None]
) -> None:
    value, sigma = value
    if role == "auger":
        state.auger_ke, state.auger_sigma = value, sigma
    else:
        state.auger_param, state.param_sigma = value, sigma


def _apply_sigma(state: ChemicalState, target: str, value: float | None) -> None:
    if value is None:
        return
    if target == "be":
        state.be_sigma = value
    elif target == "auger":
        state.auger_sigma = value
    elif target == "param":
        state.param_sigma = value


def _own_orbital(text: str, element: ElementKB) -> str | None:
    """文本里本元素的第一个轨道记号（如 ``Ge3d``）；没有则为 None。"""
    found = re.findall(rf"{element.symbol}\d[spdf]", text)
    return found[0] if found else None


def _table_orbital(title: str, element: ElementKB, header: list[str]) -> str:
    """化学态表归属的轨道。每个化学态的结合能取自结合能一栏，表就按这一栏里本元素的轨道记号归属，标题与它不一致时也以它为准；
    这一栏没写轨道时取标题里的；两处都没有才退回元素的第一个主峰。"""
    be_col = _col_of(_classify_columns(header), "be", 1)
    for text in (header[be_col] if be_col < len(header) else "", title):
        found = _own_orbital(text, element)
        if found is not None:
            return found
    return element.orbitals[0] if element.orbitals else "main"


def _read_table_rows(section: list[str], start: int) -> tuple[list[list[str]], int]:
    """读取当前小节的表格行，在下一个小节标题前停止。"""
    rows: list[list[str]] = []
    index = start
    while index < len(section) and not section[index].startswith("###"):
        line = section[index]
        if line.startswith("|") and not _is_sep(line):
            rows.append(_cells(line))
        index += 1
    return rows, index


def _apply_element_table(title: str, rows: list[list[str]], element: ElementKB) -> None:
    """基本信息表为键值对；化学态表的首行为表头。"""
    if "基本信息" in title:
        _parse_basic_table(rows, element)
    elif rows:
        _parse_state_table(rows[1:], rows[0], element, _table_orbital(title, element, rows[0]))


def parse_textbook(path: str | Path = DEFAULT_KB) -> dict[str, ElementKB]:
    """解析知识库 Markdown，返回 元素符号 → ElementKB。"""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    elements: dict[str, ElementKB] = {}
    section: list[str] = []

    def flush() -> None:
        if not section:
            return
        m = _ELEMENT_RE.match(section[0].removeprefix("## ").strip())
        if not m:
            section.clear()
            return
        element = ElementKB(symbol=m.group(2), name_zh=m.group(1))
        i = 1
        while i < len(section):
            line = section[i]
            if line.startswith("###"):
                rows, i = _read_table_rows(section, i + 1)
                _apply_element_table(line, rows, element)
            else:
                i += 1
        if element.tables or element.main_peaks:
            elements[element.symbol] = element
        section.clear()

    for line in text.splitlines():
        if line.startswith("## ") and not line.startswith("###"):
            flush()
            section.append(line)
        elif section:
            section.append(line)
    flush()
    return elements


class TextbookKB:
    """知识库查询门面。"""

    def __init__(self, elements: dict[str, ElementKB]) -> None:
        self.elements = elements

    @classmethod
    def load(cls, path: str | Path = DEFAULT_KB) -> "TextbookKB":
        return cls(parse_textbook(path))

    def find_by_region(self, region_name: str) -> ElementKB | None:
        """区域名（如 ``P4·Cu2p``/``O1s``/``ZnLM2``）→ 对应元素条目。"""
        token = region_name.split("·")[-1].strip()
        for size in (2, 1):
            if len(token) > size:
                symbol = token[:size]
                if symbol[0].isupper() and symbol[:1].isalpha():
                    if symbol.isalpha() and symbol in self.elements:
                        return self.elements[symbol]
        return None
