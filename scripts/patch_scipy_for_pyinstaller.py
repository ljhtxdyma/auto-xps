"""PyInstaller 冻结兼容补丁：scipy stats 尾部清理块的 ``del obj`` 守卫。

背景：scipy/stats/_distn_infrastructure.py 模块级尾部
``for obj in [s for s in dir() if s.startswith('_doc_')]: exec('del ' + obj)``
后跟裸 ``del obj``；在本机 Python 3.12.0 + PyInstaller 冻结导入器下，
循环列表取空导致 ``del obj`` 抛 NameError（PyInstaller#7992 同型问题，
最小复现见 docs/notes/packaging.md）。源码运行不受影响。

补丁将裸 ``del obj`` 改为 try/NameError 守卫，幂等可重跑。

用法：.venv/Scripts/python scripts/patch_scipy_for_pyinstaller.py
"""
from __future__ import annotations

import sys
from pathlib import Path

TARGET = (
    Path(sys.executable).resolve().parents[1] / "Lib" / "site-packages"
    / "scipy" / "stats" / "_distn_infrastructure.py"
)
_NEEDLE = "    exec('del ' + obj)\ndel obj\n"
_PATCH = (
    "    exec('del ' + obj)\n"
    "try:\n    del obj\nexcept NameError:\n    pass  # PyInstaller 冻结态空循环守卫\n"
)


def main() -> int:
    src = TARGET.read_text(encoding="utf-8")
    if _PATCH in src:
        print(f"已打过补丁，跳过：{TARGET}")
        return 0
    if src.count(_NEEDLE) != 1:
        raise SystemExit(f"锚点异常（count={src.count(_NEEDLE)}），中止以免误伤")
    TARGET.write_text(src.replace(_NEEDLE, _PATCH), encoding="utf-8")
    print(f"已补丁：{TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
