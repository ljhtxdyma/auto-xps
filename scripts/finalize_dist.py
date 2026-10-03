"""补齐发行候选文档；验证完成后可更新桌面快捷方式。"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist" / "AutoXPS"
ASSETS = ROOT / "scripts" / "dist_assets"


def copy_dist_assets(target_dir: Path = DIST) -> list[Path]:
    target_dir = Path(target_dir).resolve()
    if not (target_dir / "AutoXPS.exe").is_file():
        raise ValueError(f"缺少 {target_dir / 'AutoXPS.exe'}，请先构建候选")
    sources = list(sorted(ASSETS.iterdir())) + [ROOT / "data/assets/app.ico", ROOT / "LICENSE", ROOT / "LICENSE-NOTICES.md"]
    if not all(source.is_file() for source in sources):
        raise ValueError("分发配套文件缺失或包含非文件条目")
    copied = []
    for source in sources:
        destination = target_dir / source.name
        shutil.copyfile(source, destination)
        copied.append(destination)
    return copied


def _ps_literal(value) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def make_desktop_shortcut(target_dir: Path = DIST) -> None:
    target_dir = Path(target_dir).resolve()
    exe, icon = target_dir / "AutoXPS.exe", target_dir / "app.ico"
    if not exe.is_file() or not icon.is_file():
        raise ValueError("创建快捷方式前必须有 AutoXPS.exe 与 app.ico")
    commands = [
        "$ErrorActionPreference = 'Stop'",
        "$shell = New-Object -ComObject WScript.Shell",
        "$desktop = [Environment]::GetFolderPath('Desktop')",
        "$shortcut = $shell.CreateShortcut((Join-Path $desktop 'AutoXPS.lnk'))",
        f"$shortcut.TargetPath = {_ps_literal(exe)}",
        f"$shortcut.WorkingDirectory = {_ps_literal(target_dir)}",
        f"$shortcut.IconLocation = {_ps_literal(icon)}",
        "$shortcut.Description = 'AutoXPS - XPS analysis workspace'",
        "$shortcut.Save()",
    ]
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", "; ".join(commands)], check=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-dir", type=Path, default=DIST)
    parser.add_argument("--skip-shortcut", action="store_true", help="候选验证阶段不更新正式桌面入口")
    args = parser.parse_args(argv)
    for destination in copy_dist_assets(args.target_dir):
        print(f"已拷贝 {destination}")
    if not args.skip_shortcut:
        make_desktop_shortcut(args.target_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
