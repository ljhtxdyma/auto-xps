"""运行时兼容垫片（轻量、无第三方依赖，可先于一切导入）。

harden_six：six 的合成导入器 ``_SixMetaPathImporter`` 缺 ``_path`` 属性，
Python 3.12.0 ``_module_repr_from_spec`` 的命名空间分支会因此抛
AttributeError。正常顺序没人 repr 这些合成模块；但 PyInstaller 的
``pyi_rth_pyside6`` 在应用脚本之前就 import PySide6.QtCore，shiboken 的
导入检查钩子随即生效，此后任何 ``six.moves`` 惰性成员（dateutil 经
pandas/lmfit 大量使用）被钩子 inspect 时即触发。补一个无害的类级
``_path`` 后，**Qt 与科学栈的导入顺序不再受约束**（源码态、冻结态通吃）。
"""
from __future__ import annotations


def harden_six() -> None:
    import six

    if not hasattr(six._SixMetaPathImporter, "_path"):
        six._SixMetaPathImporter._path = []
