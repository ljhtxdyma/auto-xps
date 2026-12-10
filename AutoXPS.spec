# -*- mode: python ; coding: utf-8 -*-
"""AutoXPS 打包规格：onedir、无控制台、带图标，data/ 只带资产不带数据集。

构建：.venv/Scripts/pyinstaller.exe --noconfirm AutoXPS.spec
产物：dist/AutoXPS/AutoXPS.exe（双击即用；桌面快捷方式指向它）
"""
from pathlib import Path

ROOT = Path(SPECPATH)
DATA = ROOT / "data"

# 与 wheel 共用资源白名单，训练集与训练日志不进入运行发行包。
import tomllib

CONFIG = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
PATTERNS = CONFIG["tool"]["setuptools"]["package-data"]["autoxps.data"]
datas = []
for pattern in PATTERNS:
    matches = sorted(path for path in DATA.glob(pattern) if path.is_file())
    if not matches:
        raise FileNotFoundError(f"必需运行资源缺失: data/{pattern}")
    datas.extend((str(path), str(Path("data") / path.relative_to(DATA).parent)) for path in matches)
for family in ("co2p", "cu2p", "fe2p"):
    for name in ("best.json", "best.pt"):
        if not (DATA / "models" / family / name).is_file():
            raise FileNotFoundError(f"必需模型缺失: {family}/{name}")
for required in (DATA / "assets" / "app.ico", DATA / "assets" / "splash.png",
                 DATA / "knowledge" / "元素XPS知识库.md", ROOT / "LICENSE", ROOT / "LICENSE-NOTICES.md",
                 ROOT / "autoxps_vamas" / "NOTICE"):
    if not required.is_file():
        raise FileNotFoundError(f"必需运行资产缺失: {required}")
datas += [(str(ROOT / "LICENSE"), "."), (str(ROOT / "LICENSE-NOTICES.md"), "."),
          (str(ROOT / "autoxps_vamas" / "NOTICE"), "autoxps_vamas")]
for name in ("kratos_dset_schema.py", "kratos_dset_NOTICE.txt", "kratos_dset_LGPL-2.1.txt"):
    source = ROOT / "src" / "autoxps" / "core" / "importers" / name
    if not source.is_file():
        raise FileNotFoundError(f"必需 DSET LGPL 源码/许可缺失: {source}")
    datas.append((str(source), "autoxps/core/importers"))
# “帮助 → 使用指南”读取的文档：从使用指南出发沿相对链接可达的全部文件；发行包沿用仓库的目录布局。
DOCS = ("docs/public/user-guide.md", "docs/public/formats.md", "docs/public/validation.md",
        "docs/public/open-source.md", "docs/architecture.md", "docs/fit-diagnostics.md",
        "docs/importer-maintenance.md", "DEVELOPMENT.md", "AGENTS.md", "CONTRIBUTING.md",
        "SECURITY.md", "data/models/NOTICE")
for relative in DOCS:
    if not (ROOT / relative).is_file():
        raise FileNotFoundError(f"必需文档缺失: {relative}")
datas += [(str(ROOT / relative), str(Path(relative).parent)) for relative in DOCS]

a = Analysis(
    [str(ROOT / "src" / "autoxps" / "__main__.py")],
    pathex=[str(ROOT / "src"), str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=["autoxps_vamas", "autoxps_vamas.vamas_parser"],
    hookspath=[],
    hooksconfig={},
    excludes=["tkinter"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AutoXPS",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(DATA / "assets" / "app.ico"),
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="AutoXPS",
)
