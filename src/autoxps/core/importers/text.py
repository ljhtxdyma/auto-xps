"""严格两列结合能（eV）文本：UTF-8 / 带 BOM 的 UTF-16、可选首标签或 MultiPak ASCII 导出文件头。"""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from autoxps.core.model import XPSRegion

_CONTROLS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_ENERGY_HEADER = re.compile(
    r"^(?P<axis>binding\s+energy|kinetic\s+energy|b\.?e\.?|k\.?e\.?|energy|x|结合能|动能|能量)"
    r"(?=$|[\s/:：\[(（])(?:\s*[:：]?\s*[/\[(（]?\s*(?P<unit>kev|mev|ev|j)(?!\w)\s*[\])）]?)?",
    re.IGNORECASE,
)
_ORDINATE_HEADER = re.compile(
    r"(?:counts?(?:\s*/\s*s|\s+per\s+second)?|intensity|cps|count\s+rate|signal|y|i|计数|强度|计数率)"
    r"(?:\s*[\[(（].*[\])）])?", re.IGNORECASE,
)
_REGION_MARKER = re.compile(
    r"(?:region|spectrum|区域|谱区)(?:\s*[:=：]\s*|\s+)\S.*|[A-Z][a-z]?\s*\d+[spdf](?:\d+/\d+)?",
    re.IGNORECASE,
)
_COUNT_LINE = re.compile(r"[1-9]\d*,?")
_EXPORT_WARNING = ("ASCII 导出不含采集参数：按结合能（eV）读取，强度单位、激发源能量与通能未知；"
                    "需要俄歇分析时请核对光源设置。")


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    try:
        text = raw.decode(encoding)
    except UnicodeError as exc:
        raise ValueError(f"文件 {path.name} 文本编码无效（需要 UTF-8 或带 BOM 的 UTF-16）") from exc
    if _CONTROLS.search(text):
        raise ValueError(f"文件 {path.name} 含 NUL 或非法控制字符")
    return text


def _parts(line: str) -> list[str]:
    # Whitespace exports often end with tabs; CSV empty fields are significant.
    return [part.strip() for part in line.split(",")] if "," in line else line.split()


def _parse_line(line: str) -> tuple[float, float] | None:
    parts = _parts(line)
    if len(parts) != 2:
        return None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _label(line: str, number: int) -> str:
    parts = _parts(line)
    if re.match(r"^[+-]?(?:\d|\.\d)", line) or any(_is_number(part) for part in parts):
        raise ValueError(f"第 {number} 行必须恰好包含两列数值")
    if "," in line and (len(parts) != 2 or not all(parts)):
        raise ValueError(f"第 {number} 行标签必须对应两列，不能有空列")
    _check_axis_declaration(line)
    return line.replace(",", " ").strip()


def _check_axis_declaration(line: str) -> None:
    """识别轴声明，不依赖 CSV 第二列名字，也不猜测任意谱名里的词。"""
    column = re.split(r"[,\t]", line, maxsplit=1)[0].strip().strip('"')
    header = _ENERGY_HEADER.match(column)
    if header is None:
        return
    remainder = column[header.end():].strip()
    if remainder[:1] in {"[", "(", "（", "/"}:
        raise ValueError("两列文本要求结合能 eV；能量列声明了未知单位")
    if not remainder or header["unit"] or _ORDINATE_HEADER.fullmatch(remainder):
        _validate_energy_header(header)


def _validate_energy_header(header: re.Match) -> None:
    axis = " ".join(header["axis"].casefold().replace(".", "").split())
    unit = (header["unit"] or "ev").casefold()
    if axis in {"ke", "kinetic energy", "动能"} or unit != "ev":
        raise ValueError("两列文本要求结合能 eV；动能或 keV 列头需要专用导入器")


def _content_line(line: str, has_data: bool) -> str:
    if not line.startswith("#"):
        return line
    comment = line[1:].strip()
    _check_axis_declaration(comment)
    if has_data and _REGION_MARKER.fullmatch(comment):
        raise ValueError("两列文本包含第二个谱区声明，不能合并不同谱区")
    return ""


def _field(line: str) -> str:
    # MultiPak 的 CSV 导出给文件头的每一行（包括列数行）都补一个结尾逗号。
    return line[:-1].strip() if line.endswith(",") else line


def _columns(line: str) -> int | None:
    parts = _parts(line)
    return len(parts) if parts and all(_is_number(part) for part in parts) else None


def _is_count_line(line: str, following: str) -> bool:
    # 列数行声明的强度列数之后紧接第一条数据行（能量加 N 列强度）；文件头里恰好是整数的注释后面跟的是文字。
    return (_COUNT_LINE.fullmatch(line) is not None
            and _columns(following.strip()) == (int(_field(line)) + 1))


def _single_intensity(line: str, number: int) -> None:
    count = _field(line)
    if count != "1":
        raise ValueError(f"第 {number} 行声明了 {count} 列强度；两列文本只支持声明 1 列强度的导出")


def _export_header(lines: list[str]) -> list[tuple[int, str]]:
    """MultiPak ASCII 导出的文件头：区域标签之前的每一行（行号, 内容）；不是这种布局时返回空表。

    这种导出在数据行之前依次写样品名、注释、区域标签和一行列数声明。只有列数行之前都是文字行、
    列数行之后紧接两列数值行时才认定；其余文件仍按普通两列文本读取，报错不变。
    """
    header: list[tuple[int, str]] = []
    for number, (line, following) in enumerate(zip(lines, lines[1:]), 1):
        line = _content_line(line.strip(), False)
        if not line:
            continue
        if _parse_line(line) is not None:
            break  # 列数行之前已经有数值行
        if _is_count_line(line, following):
            if not header:
                break  # 列数行之前没有区域标签
            _single_intensity(line, number)
            return header
        field = _field(line)
        if field:
            _check_axis_declaration(field)
            header.append((number, field))
    return []


def _rows(lines: list[str], start: int) -> list[tuple[float, float]]:
    """列数行之后只允许两列数值行和注释；出现别的行就报行号，不静默截断。"""
    rows = []
    for number, line in enumerate(lines[start:], start + 1):
        line = _content_line(line.strip(), True)
        if not line:
            continue
        parsed = _parse_line(line)
        if parsed is None:
            raise ValueError(f"第 {number} 行必须恰好包含两列数值")
        rows.append(parsed)
    return rows


def _parse_plain(lines: list[str]) -> tuple[str | None, list[tuple[float, float]]]:
    label = None
    rows = []
    for number, line in enumerate(lines, 1):
        line = _content_line(line.strip(), bool(rows))
        if not line:
            continue
        parsed = _parse_line(line)
        if parsed is None:
            if rows or label is not None:
                raise ValueError(f"第 {number} 行必须恰好包含两列数值")
            label = _label(line, number)
        else:
            rows.append(parsed)
    return label, rows


def _parse_text(text: str) -> tuple[str | None, list[tuple[float, float]], list[str] | None]:
    """返回（区域名, 数据行, 导出文件头）；普通两列文本没有文件头，返回 None。"""
    lines = text.splitlines()
    export = _export_header(lines)
    if not export:
        return (*_parse_plain(lines), None)
    number, label = export.pop()
    return _label(label, number), _rows(lines, number + 1), [field for _, field in export]


def read_two_column(path: str | Path) -> list[XPSRegion]:
    """读一个两列谱，拒绝坏行、多列或多个数据块以免静默丢失数据。"""
    path = Path(path)
    label, rows, header = _parse_text(_read_text(path))
    if len(rows) < 2:
        raise ValueError(f"文件 {path.name} 中未找到足够的两列数值行")
    values = np.asarray(rows, dtype=np.float64)
    meta = {"source": str(path)}
    if header is not None:
        # 导出里没有强度单位、激发源能量和通能：原样保留文件头，并提示这些参数未知。
        meta.update(export_header=header, import_warnings=[_EXPORT_WARNING])
    return [XPSRegion(name=label or path.stem, be=values[:, 0], counts=values[:, 1], meta=meta)]
