"""会话持久化：完整快照（V2）及旧版数据源列表兼容接口。"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from autoxps.core._session_codec import (
    decode_workspace, encode_workspace, normalize_state, sources_list,
)

_FORMAT = "autoxps-session"


def _reject_constant(value):
    raise ValueError(f"会话中不允许非有限数值: {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"会话中含重复字段: {key}")
        result[key] = value
    return result


def _load_document(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"),
                          parse_constant=_reject_constant, object_pairs_hook=_unique_object)
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise ValueError(f"{path.name} 不是有效的会话文件: {exc}") from exc
    if not isinstance(data, dict) or data.get("format") != _FORMAT:
        raise ValueError(f"{path.name} 不是有效的会话文件（格式不符）")
    return data


def _atomic_write(path: Path, data: dict) -> Path:
    """验证、编码先完成；同目录替换失败时不损坏已有会话。"""
    text = json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False)
    temporary = None
    try:
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                             prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    except OSError as exc:
        raise ValueError(f"无法保存会话 {path.name}: {exc}") from exc
    return path


def save_session(path: str | Path, source_paths: list[str]) -> Path:
    """兼容接口：保存旧版源路径列表；完整恢复请用 save_workspace。"""
    sources = sources_list(source_paths)
    if not sources:
        raise ValueError("当前没有已加载的数据源，无可保存会话")
    return _atomic_write(Path(path), {"format": _FORMAT, "sources": sources})


def read_session(path: str | Path) -> list[str]:
    """兼容接口：读取旧版或完整快照中的源路径列表。"""
    return read_workspace(path)["sources"]


def save_workspace(path: str | Path, regions, analyses, sources, state) -> Path:
    """原子保存原始光谱、分析结果与界面状态；分析缓存键为 id(region)。"""
    try:
        payload = encode_workspace(regions, analyses, sources, state)
    except RecursionError as exc:
        raise ValueError("会话嵌套过深或包含循环引用") from exc
    return _atomic_write(Path(path), {"format": _FORMAT, "version": 2, **payload})


def read_workspace(path: str | Path) -> dict:
    """读取完整快照并重建对象身份，旧会话返回 legacy=True 和 sources。"""
    data = _load_document(Path(path))
    version = data.get("version", 1)
    if type(version) is not int or version not in (1, 2):
        raise ValueError(f"会话版本不支持: {version!r}")
    if version == 1:
        if set(data) - {"format", "version", "sources"}:
            raise ValueError("旧版会话包含未知字段")
        return {"legacy": True, "sources": sources_list(data.get("sources"))}
    try:
        return {"legacy": False, **decode_workspace(data)}
    except RecursionError as exc:
        raise ValueError("会话嵌套过深") from exc
