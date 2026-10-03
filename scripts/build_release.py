"""从限定的 Windows 工具链 PATH 构建新候选，避免宿主软件 DLL 污染。"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def clean_build_environment(environment, executable=None, base_prefix=None) -> dict:
    result = dict(environment)
    windows = result.get("SystemRoot") or result.get("SYSTEMROOT")
    if not windows:
        raise ValueError("此构建脚本需要 Windows SystemRoot")
    system = Path(windows)
    paths = [Path(executable or sys.executable).parent, Path(base_prefix or sys.base_prefix),
             system / "System32", system, system / "System32/Wbem",
             system / "System32/WindowsPowerShell/v1.0"]
    result["PATH"] = os.pathsep.join(str(path) for path in paths)
    for key in ("PYTHONPATH", "PYTHONHOME", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH"):
        result.pop(key, None)
    result.update(PYTHONNOUSERSITE="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    return result


def _require_fresh_directory(path: Path) -> Path:
    path = path.resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"请使用全新的构建目录，避免旧缓存与产物混入：{path}")
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distpath", type=Path, required=True)
    parser.add_argument("--workpath", type=Path, required=True)
    args = parser.parse_args(argv)
    distribution = _require_fresh_directory(args.distpath)
    work = _require_fresh_directory(args.workpath)
    if distribution == work:
        raise ValueError("产物目录与构建缓存目录必须不同")
    environment = clean_build_environment(os.environ)
    commands = [
        [sys.executable, str(ROOT / "scripts/patch_scipy_for_pyinstaller.py")],
        [sys.executable, "-m", "PyInstaller", "--noconfirm", "--distpath", str(distribution),
         "--workpath", str(work), str(ROOT / "AutoXPS.spec")],
    ]
    print("构建 PATH: " + environment["PATH"], flush=True)
    for command in commands:
        subprocess.run(command, cwd=ROOT, env=environment, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
