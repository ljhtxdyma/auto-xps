"""数据资产根路径解析：源码、wheel 安装与 PyInstaller 冻结三态。

源码布局 ``AutoXPS/src/autoxps/paths.py`` 时数据在仓库根的 ``data/``；
PyInstaller onedir 打包后，``--add-data`` 的资源落在 ``sys._MEIPASS``
（即 ``AutoXPS/_internal``）下的 ``data/``。所有模块一律经本模块取
数据路径，禁止各自 ``parents[N]`` 硬算（层级随文件深度漂移）。
wheel 将白名单资源安装到 ``autoxps/data/``，无需源码仓库。
"""
from __future__ import annotations

import sys
from pathlib import Path


def app_root() -> Path:
    """应用根目录（``data/`` 的父目录）。"""
    if getattr(sys, "frozen", False):  # PyInstaller
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    package = Path(__file__).resolve().parent
    if package.joinpath("data").is_dir():
        return package
    return package.parents[1]


def data_path(*parts: str) -> Path:
    """``data/`` 下的子路径，如 ``data_path("models", "co2p")``。"""
    return app_root().joinpath("data", *parts)


def asset_path(name: str) -> Path:
    """``data/assets/`` 下的资产文件名。"""
    return data_path("assets", name)
