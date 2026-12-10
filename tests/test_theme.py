"""字体文件注入：只有字体数据库确实收下了文件才记为已注入；文件不存在时不去问数据库。

用替身字体数据库，不依赖本机装了哪些字体，也不需要 QApplication。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from autoxps.gui import theme
from contracts import call


class FakeFontDatabase:
    """替身字体数据库：记录被要求加载的文件，按脚本依次返回字体编号（负数 = 加载失败）。"""

    def __init__(self, results):
        self.results, self.asked = list(results), []

    def addApplicationFont(self, path):  # 与静态方法相同的调用形式
        self.asked.append(Path(path))
        return self.results.pop(0) if self.results else -1


@pytest.fixture
def font_api(monkeypatch, tmp_path):
    import PySide6.QtGui as qt_gui

    for name in ("first.ttf", "second.ttf"):
        (tmp_path / name).write_bytes(b"font")
    files = (str(tmp_path / "first.ttf"), str(tmp_path / "second.ttf"), str(tmp_path / "missing.ttf"))
    fake = FakeFontDatabase([0])
    monkeypatch.setattr(qt_gui, "QFontDatabase", fake)
    monkeypatch.setattr(theme, "_FONT_FILES", files)
    monkeypatch.setattr(theme, "_FONT_INJECTED", False)
    return fake


@pytest.mark.parametrize("font_id", [0, 7])
def test_injection_is_recorded_when_the_database_accepts_the_file(font_api, font_id):
    font_api.results = [font_id]
    assert call(theme._inject_font_file, None) is True
    assert theme._FONT_INJECTED is True
    assert font_api.asked == [Path(theme._FONT_FILES[0])]
    assert call(theme._inject_font_file, None) is True  # 已注入后不再加载
    assert len(font_api.asked) == 1


def test_rejected_file_keeps_trying_and_never_records_injection(font_api):
    font_api.results = [-1, -1]
    assert call(theme._inject_font_file, None) is False
    assert theme._FONT_INJECTED is False
    assert font_api.asked == [Path(item) for item in theme._FONT_FILES[:2]]  # 不存在的第三个没交给数据库
    assert call(theme._inject_font_file, None) is False
    assert len(font_api.asked) == 4


def test_missing_font_files_are_never_handed_to_the_database(font_api, monkeypatch, tmp_path):
    monkeypatch.setattr(theme, "_FONT_FILES", (str(tmp_path / "missing.ttf"),))
    assert call(theme._inject_font_file, None) is False
    assert font_api.asked == [] and theme._FONT_INJECTED is False
