"""真实 QThread 的来源、收尾和取消语义。"""
import threading
import time

import numpy as np
import pytest
from PySide6.QtCore import QThread
from shiboken6 import isValid
from PySide6.QtWidgets import QApplication

from autoxps.gui.main_window import MainWindow
from contracts import call, require

_PENDING = []  # 尚未被测试释放的受控预测器：夹具收尾时统一放行，避免线程留在运行中


@pytest.fixture
def job_window(tmp_path):
    app = QApplication.instance() or QApplication([])
    win = call(MainWindow)
    for name in ("Fe2p", "Cu2p"):
        path = tmp_path / f"{name}.csv"
        np.savetxt(path, np.column_stack((np.arange(705, 710), [1, 2, 4, 2, 1])), delimiter=",")
        call(win.load_file, path)
    require(len(win._regions) == 2, "夹具导入的两条谱应全部进入工作区")  # 失败由 conftest 在调用阶段以断言报出
    win._tabs.setCurrentIndex(0)
    _PENDING.clear()
    yield win
    for predictor in _PENDING:
        predictor.release.set()
    _PENDING.clear()
    worker = win._worker
    if worker is not None:
        worker.requestInterruption()
        if not worker.wait(60000):  # 用例中途失败也不能把运行中的线程留给解释器退出（会直接中止进程）
            worker.terminate()
            worker.wait(5000)
    app.processEvents()
    win.close()


def pump_until(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.005)
    assert predicate(), "后台任务未按期完成"


class ControlledPredictor:
    library = None

    def __init__(self, phase="iron", fail=False):
        self.started = threading.Event()
        self.release = threading.Event()
        self.phase = phase
        self.fail = fail
        _PENDING.append(self)

    def predict(self, region):
        self.started.set()
        assert self.release.wait(5), "测试没有释放后台预测"
        if self.fail:
            raise ValueError("测试预测失败")
        return {"phases": [self.phase], "fractions": np.array([1.0]), "std": np.array([0.01])}


@pytest.mark.parametrize("existing", [False, True])
def test_background_completion_keeps_source_after_tab_switch(job_window, existing):
    win = job_window
    a, b = win._regions
    other = {"phases": ["copper"], "fractions": np.array([1.0]), "std": np.array([0.03])}
    if existing:
        win._tabs.setCurrentIndex(1)
        call(win._on_analysis_done, other)
        win._tabs.setCurrentIndex(0)
    predictor = ControlledPredictor()
    call(win._start_worker, predictor, a)
    assert predictor.started.wait(2)
    worker = win._worker
    try:
        win._tabs.setCurrentIndex(1)
        predictor.release.set()
        pump_until(lambda: id(a) in win._analyses)
        assert win._current_region is b
        assert win._last_analysis is (other if existing else None)
        assert (id(b) in win._analyses) is existing
        assert win.current_table().rowCount() == (1 if existing else 0)
        win._tabs.setCurrentIndex(0)
        assert win.current_table().item(0, 0).text() == "iron"
        assert "_source_region" not in win._analyses[id(a)]
    finally:
        predictor.release.set()
        worker.wait(5000)
        QApplication.processEvents()


def test_batch_advances_only_after_thread_finishes_even_on_current_region(job_window, monkeypatch):
    win = job_window
    a, b = win._regions
    first, second = ControlledPredictor("first"), ControlledPredictor("second")
    monkeypatch.setattr(win, "_get_predictor", lambda r: first if r is a else second)
    win._batch_queue = [a, b]
    call(win._run_next_batch)
    first_worker = win._worker
    try:
        assert first.started.wait(2)
        first.release.set()
        pump_until(second.started.is_set)
        # 界面回收线程对象与这里的检查存在竞争：对象已销毁同样说明首个线程已结束。
        assert not isValid(first_worker) or not first_worker.isRunning()
        second.release.set()
        pump_until(lambda: win._worker is None)
        assert len(win._analyses) == 2
        assert win._analyze_btn.isEnabled()
        assert win._batch_region is None
    finally:
        first.release.set()
        second.release.set()


def test_cancel_discards_running_result_and_remaining_queue(job_window, monkeypatch):
    win = job_window
    predictor = ControlledPredictor()
    monkeypatch.setattr(win, "_get_predictor", lambda r: predictor)
    win._batch_queue = list(win._regions)
    call(win._run_next_batch)
    try:
        assert predictor.started.wait(2)
        win.cancel_analysis()
        predictor.release.set()
        pump_until(lambda: win._worker is None)
        assert not win._analyses and not win._batch_queue
        assert win._analyze_btn.isEnabled()
        assert "取消" in win.statusBar().currentMessage()
    finally:
        predictor.release.set()


def test_failed_batch_region_does_not_stop_following_region(job_window, monkeypatch):
    win = job_window
    bad, good = ControlledPredictor(fail=True), ControlledPredictor("good")
    bad.release.set()
    good.release.set()
    monkeypatch.setattr(win, "_get_predictor", lambda r: bad if r is win._regions[0] else good)
    win._batch_queue = list(win._regions)
    call(win._run_next_batch)
    pump_until(lambda: win._worker is None)
    assert set(win._analyses) == {id(win._regions[1])}
    assert "测试预测失败" in win._log.toPlainText()


def test_completion_slot_runs_in_gui_thread(job_window):
    win = job_window
    predictor = ControlledPredictor()
    predictor.release.set()
    threads = []
    original = win._display_analysis
    win._display_analysis = lambda result: (threads.append(QThread.currentThread()), original(result))
    call(win._start_worker, predictor, win._regions[0])
    pump_until(lambda: win._worker is None)
    assert threads == [QApplication.instance().thread()]


def test_busy_import_is_rejected_and_close_waits_for_safe_completion(job_window, tmp_path):
    from PySide6.QtGui import QCloseEvent

    win = job_window
    predictor = ControlledPredictor()
    call(win._start_worker, predictor, win._regions[0])
    try:
        assert predictor.started.wait(2)
        win.load_file(tmp_path / "unrelated.csv")
        call(win._on_open_session)
        assert len(win._regions) == 2
        assert "分析进行中" in win.statusBar().currentMessage()
        event = QCloseEvent()
        win.closeEvent(event)
        assert not event.isAccepted()
        predictor.release.set()
        pump_until(lambda: win._worker is None)
        assert not win._analyses
    finally:
        predictor.release.set()


def test_batch_skips_unavailable_predictor_and_finishes(job_window, monkeypatch):
    win = job_window
    def unavailable(region):
        raise ValueError("模型缺失")
    monkeypatch.setattr(win, "_get_predictor", unavailable)
    win._batch_queue = list(win._regions)
    call(win._run_next_batch)
    assert not win._batch_queue and win._worker is None
    assert win._analyze_btn.isEnabled()
    assert "模型缺失" in win._log.toPlainText()


@pytest.mark.parametrize("stage", ["success", "predict_cancel", "refine_cancel", "failure"])
def test_worker_signal_contract_at_each_stage(job_window, monkeypatch, stage):
    from autoxps.gui.workers import AnalysisWorker

    predictor = ControlledPredictor(fail=stage == "failure")
    predictor.release.set()
    region = job_window._regions[0]
    worker = call(AnalysisWorker, predictor, region)
    checks = iter([stage == "predict_cancel", stage == "refine_cancel"])
    monkeypatch.setattr(worker, "isInterruptionRequested", lambda: next(checks))
    results, failures, progress = [], [], []
    worker.finished_ok.connect(results.append)
    worker.failed.connect(failures.append)
    worker.progress.connect(progress.append)
    # 同步检查精确的信号协议；另有上面的真实QThread测试检查线程与生命周期。
    worker.run()
    assert len(progress) == (1 if stage in ("predict_cancel", "failure") else 2)
    assert bool(failures) is (stage == "failure")
    assert bool(results) is (stage == "success")
    if results:
        assert results[0]["_source_region"] is region
        assert results[0]["refined"] is None
        assert results[0]["phases"] == ["iron"]


@pytest.mark.parametrize("mode", ["cancel", "malformed", "valid"])
def test_open_session_feedback_and_cancel_preserves_existing_data(job_window, tmp_path, monkeypatch, mode):
    from PySide6.QtWidgets import QFileDialog
    from autoxps.core.session import save_session

    win = job_window
    target = tmp_path / "session.axp.json"
    if mode == "valid":
        call(save_session, target, [str(tmp_path / "Fe2p.csv")])
    else:
        target.write_text("not json", encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("" if mode == "cancel" else str(target), ""))
    call(win._on_open_session)
    if mode == "valid":
        assert "恢复 1/1" in win.statusBar().currentMessage()
        assert len(win._regions) == 1  # 打开会话替换现场；普通打开文件才追加
    else:
        assert len(win._regions) == 2
        if mode == "malformed":
            assert "有效的会话" in win.statusBar().currentMessage()
