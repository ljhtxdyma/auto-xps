"""导入器统一入口：按扩展名嗅探分发。"""
from __future__ import annotations

import os
from pathlib import Path
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from autoxps.core.importers.text import read_two_column
from autoxps.core.model import XPSRegion
from autoxps.core.context import bind_source
from autoxps.core.importers.reporting import ImportFailure, ImportResult, reported_file
from autoxps.core.provenance import record_digest

_TEXT_EXTS = {".csv", ".txt", ".dat", ".asc"}
_INPUT_ERRORS = (ValueError, OSError, BadZipFile, ParseError)
_BOM = b"\xef\xbb\xbf"
_VAMAS_SIGNATURE = b"VAMAS Surface Chemical Analysis Standard Data Transfer Format 1988 May 4"


def _load_kfitting(path: Path) -> list[XPSRegion]:
    from autoxps.core.importers.kfitting import read_kfitting

    return read_kfitting(path)


def _load_avantage(path: Path) -> list[XPSRegion]:
    from openpyxl.utils.exceptions import InvalidFileException
    from autoxps.core.importers.avantage import read_avantage

    try:
        return read_avantage(path)
    except (InvalidFileException, BadZipFile, ParseError, KeyError) as exc:
        raise ValueError(f"{path.name} 不是完整可读的 Avantage 工作簿：{exc}") from exc


def _load_vamas(path: Path) -> list[XPSRegion]:
    from autoxps.core.importers.vamas import read_vamas

    return read_vamas(path)


def _load_vgd(path: Path) -> list[XPSRegion]:
    from autoxps.core.importers.vgd import read_vgd_file

    return [read_vgd_file(path)]


def _load_vgx(path: Path) -> ImportResult:
    from autoxps.core.importers.vgd import _OLE_MAGIC

    with path.open("rb") as stream:
        if stream.read(8) != _OLE_MAGIC:
            raise ValueError(f"{path.name} 不是有效的 Avantage 工程文件（OLE2）")
    result = _import_directory(path.parent, source=path, extensions={".vgd"})
    result.add_issue(path, "vgx_nearby_tree", "warning",
                     "已收集同目录树全部 VGD；尚未解析 VGX 工程成员引用，请核对是否包含其他实验。")
    return _require_regions(result, path)


def _load_spe(path: Path) -> list[XPSRegion]:
    from autoxps.core.importers.phi import read_phi

    return read_phi(path)


def _load_dset(path: Path) -> list[XPSRegion]:
    from autoxps.core.importers.kratos_dset import read_dset

    return read_dset(path)


_EXT_LOADERS = {
    ".json": _load_kfitting,
    ".xlsx": _load_avantage,
    ".xlsm": _load_avantage,
    ".vms": _load_vamas,
    ".vamas": _load_vamas,
    ".npl": _load_vamas,
    ".vgd": _load_vgd,
    ".vgx": _load_vgx,
    ".spe": _load_spe,
    ".pro": _load_spe,
    ".dset": _load_dset,
}
_LOADER_NAMES = {
    read_two_column: "两列文本", _load_vamas: "VAMAS", _load_kfitting: "KherveFitting 工程",
    _load_avantage: "Avantage 工作簿", _load_vgd: "VGD", _load_spe: "PHI SPE", _load_dset: "Kratos DSET",
}


def _loader_name(loader) -> str:
    """解析器的显示名称；名称表之外的加载器退回它的函数名，取名不影响导入。"""
    return _LOADER_NAMES.get(loader) or getattr(loader, "__name__", None) or "未知解析器"


def sniff_and_import(path: str | Path) -> ImportResult:
    """逐文件读取全部已登记格式；列表结果附带失败、跳过和警告报告。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")
    if path.is_dir():
        return _import_dir_generic(path)
    return _import_by_extension(path)


def _import_dir_generic(path: Path) -> ImportResult:
    return _require_regions(_import_directory(path, source=path), path)


def _require_regions(result: ImportResult, path: Path) -> ImportResult:
    if not result:
        raise ImportFailure(f"{path} 中没有可导入的数据文件；{result.summary()}", result)
    return result


def _import_directory(path: Path, *, source: Path, extensions=None) -> ImportResult:
    result = ImportResult()
    seen: set[str] = set()
    files = (p for p in sorted(path.rglob("*")) if p.is_file())
    for file in files:
        if extensions is not None and file.suffix.lower() not in extensions:
            continue
        _import_leaf(result, file, source, seen)
    return result


def _skip_reason(path: Path) -> tuple[str, str] | None:
    if path.name.startswith(("._", "~$")):
        return "temporary_file", "已跳过系统或工作簿临时文件"
    if path.suffix.lower() == ".vgx":
        return "project_index", "工程索引未重复展开；本目录树的 VGD 按实际文件逐一导入"
    if path.suffix.lower() not in _TEXT_EXTS | _EXT_LOADERS.keys():
        return "unsupported_format", "未登记此文件格式，未猜测其数据含义"
    return None


def _import_leaf(result: ImportResult, path: Path, source: Path, seen: set[str]) -> None:
    key = os.path.normcase(str(path.resolve()))
    if key in seen:
        result.add_issue(path, "duplicate_file", "info", "已跳过指向同一实际文件的重复路径")
        return
    seen.add(key)
    reason = _skip_reason(path)
    if reason:
        result.add_issue(path, reason[0], "info", reason[1])
        return
    _read_leaf(result, path, source)


def _read_leaf(result: ImportResult, path: Path, source: Path) -> None:
    try:
        imported = _import_by_extension(path)
    except _INPUT_ERRORS as exc:
        result.add_issue(path, "read_failed", "error", f"{type(exc).__name__}: {exc}")
        return
    _batch_context(imported, path, source)
    result.merge(imported)


def _batch_context(regions: list[XPSRegion], path: Path, source: Path) -> None:
    from autoxps.core.importers.vgd import _position_prefix

    position = _position_prefix(path) if path.suffix.lower() == ".vgd" else None
    for region in regions:
        if position:
            region.name = f"{position}·{region.name}"
        bind_source(region, source)


def _import_by_extension(path: Path) -> ImportResult:
    ext = path.suffix.lower()
    if ext in _TEXT_EXTS:
        loader = _load_vamas if _has_vamas_signature(path) else read_two_column
    else:
        loader = _EXT_LOADERS.get(ext)
    if loader is None:
        raise ValueError(
            f"不支持的文件格式: {ext}（支持 {sorted(_TEXT_EXTS)}/"
            f"{sorted(_EXT_LOADERS)}）"
        )
    regions = loader(path)
    if isinstance(regions, ImportResult):
        return regions
    if not regions:
        raise ValueError(f"{path.name} 中没有有效光谱")
    for region in regions:  # 记下实际读取这个文件的解析器；变换链记录从这里取名称
        region.meta["importer"] = _loader_name(loader)
    result = reported_file(_bind_regions(regions, path), path)
    for unreadable in record_digest(result):
        result.add_issue(unreadable, "source_digest_unavailable", "warning",
                         "无法读取源文件指纹；会话与报告将不含该文件的 SHA-256")
    return result


def _has_vamas_signature(path: Path) -> bool:
    with path.open("rb") as stream:
        # 只读足以判定标识行的字节数：最长的合法标识行是 BOM + 标识 + CRLF，不另设缓冲魔数。
        # 括号只为让两个加号的位置不同：变异引擎按位置定位运算符，不加括号时内层那个不会被变异
        line = stream.readline(len((_BOM + _VAMAS_SIGNATURE) + b"\r\n"))
    header = line.removeprefix(_BOM).rstrip(b"\r\n")
    if header.startswith(b"VAMAS") and header != _VAMAS_SIGNATURE:
        raise ValueError("VAMAS 标准标识不匹配，不能作为普通两列谱读取")
    return header == _VAMAS_SIGNATURE


def file_dialog_filter() -> str:
    """界面筛选来自实际分发表，避免拖放与文件选择支持范围不同。"""
    patterns = " ".join(f"*{suffix}" for suffix in sorted(_TEXT_EXTS | _EXT_LOADERS.keys()))
    return f"XPS 数据 ({patterns});;所有文件 (*)"


def _bind_regions(regions: list[XPSRegion], path: Path) -> list[XPSRegion]:
    """在逐文件分发层保留真实谱路径，目录导入不会混用目录作为来源。"""
    return [bind_source(region, path) for region in regions]
