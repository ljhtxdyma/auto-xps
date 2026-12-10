"""源文件指纹：导入时记录原始文件的 SHA-256 与字节数，恢复会话时发现同路径改写。

指纹只用于追溯和改写检测，不参与样本身份（见 context.sample_key），也不改变任何分析结果。
读不到的文件不记录，导入报告给出提示；旧会话没有的指纹不补造。
"""
from __future__ import annotations

import hashlib
from pathlib import Path

SHA256_KEY = "source_sha256"
BYTES_KEY = "source_bytes"


def file_digest(path: str | Path) -> tuple[str, int] | None:
    """返回 (SHA-256 十六进制, 字节数)；不是可读的普通文件时返回 None。"""
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return None
    return hashlib.sha256(raw).hexdigest(), len(raw)


def record_digest(regions) -> list[str]:
    """为已绑定来源的谱记录指纹，同一文件只读一次；返回读不到、因此未记录的路径。"""
    digests: dict[str, tuple[str, int] | None] = {}
    for region in regions:
        path = region.meta.get("source_path")
        if not path or SHA256_KEY in region.meta:
            continue
        if path not in digests:
            digests[path] = file_digest(path)
        if digests[path] is not None:
            region.meta[SHA256_KEY], region.meta[BYTES_KEY] = digests[path]
    return [path for path, digest in digests.items() if digest is None]


def changed_sources(regions) -> list[tuple[str, str, str]]:
    """保存后被改写的源文件 (路径, 保存时 SHA-256, 当前 SHA-256)；文件缺失或未记录指纹的不报。"""
    seen: set[str] = set()
    rewritten: list[tuple[str, str, str]] = []
    for region in regions:
        path = region.meta.get("source_path")
        saved = region.meta.get(SHA256_KEY)
        if not saved or not path or path in seen:
            continue
        seen.add(path)
        current = file_digest(path)
        if current is not None and current[0] != saved:
            rewritten.append((path, saved, current[0]))
    return rewritten
