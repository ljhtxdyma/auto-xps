"""Long diagnostic notes remain accessible without consuming the spectrum view."""
import pytest
from PySide6.QtWidgets import QApplication

from autoxps.gui.main_window import MainWindow
from autoxps.gui.theme import apply_theme
from contracts import call


@pytest.mark.parametrize("size", [(1100, 760), (1400, 900)])
def test_long_analysis_notes_can_scroll_to_last_line(size):
    app = QApplication.instance() or QApplication([])
    call(apply_theme, app)
    win = call(MainWindow)
    try:
        win.resize(*size)
        text = "\n".join(f"诊断记录 {index}：请结合当前能量窗口、背景、参考库和采集条件复核。" * 2
                         for index in range(16))
        win._result_note.setText(text)
        win.show()
        app.processEvents()
        area = win._result_notes_scroll
        bar = area.verticalScrollBar()
        assert bar.maximum() > 0
        assert win._result_note.text() == text
        assert win.size().width() == size[0] and win.size().height() == size[1]
        assert win.canvas.height() >= 140
        assert win._tabs.height() >= 190
        bar.setValue(bar.maximum())
        app.processEvents()
        assert bar.value() == bar.maximum()
        assert win._result_note.geometry().bottom() <= area.viewport().height()
    finally:
        win.close()
        app.processEvents()
