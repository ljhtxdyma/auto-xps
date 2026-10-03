"""Thermo Avantage 单谱 Excel 导出：按声明读取 BE/eV 与原始强度单位。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import openpyxl

from autoxps.core.model import XPSRegion

_SCAN_SUFFIX = " Scan"
_BE_LABELS = {"binding energy", "binding energy (e)", "binding energy (ev)"}


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _label(value: object) -> str:
    return " ".join(str(value or "").strip().casefold().split())


def _pair_count(rows: list[tuple]) -> int:
    return sum(_is_number(row[0]) and _is_number(row[2]) for row in rows)


def _unique_header(rows: list[tuple]) -> int | None:
    headers = [index for index, row in enumerate(rows) if _label(row[0]) == "axis"]
    if not headers:
        if _pair_count(rows) >= 2:
            raise ValueError("Avantage 数值表缺少已验证的 Axis / Energy / Elements 表头")
        return None
    if len(headers) != 1:
        raise ValueError("Avantage 多轴或多个数据块不受支持，请导出单谱 BE/eV 数据")
    return headers[0]


def _declared_points(row: tuple) -> int:
    _validate_axis_columns(row)
    if (_label(row[1]), _label(row[2])) != ("energy", "elements="):
        raise ValueError("Avantage 仅支持明确 Energy 单轴数据")
    count = row[3]
    if not _is_number(count) or not np.isfinite(count) or count != int(count):
        raise ValueError("Avantage Elements 点数必须为整数")
    if count < 0 or count == 1:
        raise ValueError("Avantage 谱至少需要两个点")
    return int(count)


def _validate_axis_columns(row: tuple) -> None:
    if any(value not in (None, "") for value in row[4:7]) or any(_label(value) == "axis" for value in row[7:]):
        raise ValueError("Avantage 存在额外轴声明，多维数据不受支持")


def _energy_label_row(rows: list[tuple], after: int) -> int:
    labels = [index for index in range(after + 1, len(rows))
              if _label(rows[index][0]).startswith(("binding energy", "kinetic energy"))]
    if len(labels) != 1:
        raise ValueError("Avantage 能量轴声明缺失、未知或重复")
    return labels[0]


def _layout(rows: list[tuple]) -> tuple[int, int] | None:
    header = _unique_header(rows)
    if header is None:
        return None
    points = _declared_points(rows[header])
    if points == 0:
        if _pair_count(rows):
            raise ValueError("Avantage 零点声明与数值数据冲突")
        return None
    return _energy_label_row(rows, header), points


def _counts_unit(value: object) -> str:
    unit = _label(value).replace(" ", "")
    units = {"counts": "counts", "count": "counts", "counts/s": "counts/s", "count/s": "counts/s",
             "cps": "counts/s", "countspersecond": "counts/s"}
    if unit not in units:
        raise ValueError("Avantage 强度单位未知或未声明，不能当作计数谱")
    return units[unit]


def _axis_metadata(label_row: tuple, unit_row: tuple) -> dict:
    _validate_header_columns(label_row, unit_row)
    if _label(label_row[0]) not in _BE_LABELS:
        raise ValueError("Avantage 仅支持已确认结合能；请从厂商软件导出 BE/eV 数据")
    if _label(unit_row[0]) != "ev":
        raise ValueError("Avantage 能量单位必须明确为 eV；请重新导出 BE/eV 数据")
    return {"origin": "Avantage", "original_axis": str(label_row[0]), "energy_unit": "eV",
            "counts_unit": _counts_unit(unit_row[2]),
            "import_warnings": ["Excel 未提供可验证的光源能量；需要俄歇分析时请核对光源设置。"]}


def _validate_header_columns(label_row: tuple, unit_row: tuple) -> None:
    extras = (*label_row[1:], unit_row[1], *unit_row[3:])
    if any(value not in (None, "") for value in extras):
        raise ValueError("Avantage 表头含额外数据列，多谱/多维数据不受支持")


def _data_row(row: tuple, number: int) -> tuple[float, float]:
    if not (_is_number(row[0]) and _is_number(row[2])):
        raise ValueError(f"Avantage 第 {number} 行能量或强度不是完整数值")
    extras = (row[1], *row[3:])
    if any(value not in (None, "") for value in extras):
        raise ValueError(f"Avantage 第 {number} 行含额外列，多谱/多维数据不受支持")
    return float(row[0]), float(row[2])


def _table_values(rows: list[tuple], start: int, count: int) -> np.ndarray:
    stop = start + count
    if stop > len(rows):
        raise ValueError("Avantage 数据被截断，与 Elements 点数不一致")
    values = [_data_row(rows[index], index + 1) for index in range(start, stop)]
    if any(value not in (None, "") for row in rows[stop:] for value in row):
        raise ValueError("Avantage 声明的数据块之后还有数据，不能静默丢弃")
    return np.asarray(values, dtype=np.float64)


def _region_from_sheet(ws, sheet_name: str) -> XPSRegion | None:
    rows = list(ws.iter_rows(min_col=1, max_col=max(4, ws.max_column), values_only=True))
    layout = _layout(rows)
    if layout is None:
        return None
    label_index, points = layout
    if label_index + 1 >= len(rows):
        raise ValueError("Avantage 缺少能量和强度单位行")
    meta = _axis_metadata(rows[label_index], rows[label_index + 1])
    values = _table_values(rows, label_index + 2, points)
    name = sheet_name.removesuffix(_SCAN_SUFFIX)
    return XPSRegion(name=name, be=values[:, 0], counts=values[:, 1], meta=meta)


def read_avantage(path: str | Path) -> list[XPSRegion]:
    """读取已验证单谱布局；无数据表可跳过，损坏的已声明谱区必须报错。"""
    path = Path(path)
    # 外层持有文件句柄；加载或延迟 XML 迭代失败时也立即释放 Windows 文件锁。
    with path.open("rb") as stream:
        regions = _read_workbook(stream)
    if not regions:
        raise ValueError(f"{path.name} 中未找到任何 * Scan / Survey 工作表")
    return regions


def _read_workbook(stream) -> list[XPSRegion]:
    wb = openpyxl.load_workbook(stream, read_only=True, data_only=True)
    try:
        return [r for sheet in wb.sheetnames if sheet == "Survey" or sheet.endswith(_SCAN_SUFFIX)
                for r in [_region_from_sheet(wb[sheet], sheet)] if r is not None]
    finally:
        wb.close()
