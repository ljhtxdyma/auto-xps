"""真实 QThread 的来源、收尾和取消语义。"""
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QThread
from shiboken6 import isValid
from PySide6.QtWidgets import QApplication

from autoxps.gui.main_window import MainWindow
from contracts import call, child_environment, require

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent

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
    require(win._tabs.count() == 3, "夹具导入后应有两个区域页和日志页")  # 区域页被误删时用例对空页取属性
    win._tabs.setCurrentIndex(0)
    _PENDING.clear()
    yield win
    for predictor in _PENDING:
        predictor.release.set()
    _PENDING.clear()
    # 用例中途失败时队列里可能还有区域：线程结束触发的 _on_analysis_finished 会接着启动下一个，
    # 那是在收尾阶段新起线程。收尾不得再启动任何任务。
    win._batch_queue.clear()
    win._batch_region = None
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
    be_grid = np.linspace(700., 800., 1001)  # 与 PhasePredictor 相同的接口：分析线程按它记录变换链

    def __init__(self, phase="iron", fail=False):
        self.started = threading.Event()
        self.release = threading.Event()
        self.phase = phase
        self.fail = fail
        _PENDING.append(self)

    def predict(self, region, n_mc=20):  # 与 PhasePredictor.predict 同签名：界面分析显式传入采样次数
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
        table = call(win.current_table)
        require(table is not None, "切到另一条谱后应有它的表格")
        assert table.rowCount() == (1 if existing else 0)
        win._tabs.setCurrentIndex(0)
        table = call(win.current_table)
        require(table is not None, "切回原谱后应有它的表格：第一个页签也是区域页")
        row = call(table.item, 0, 0)
        require(row is not None, "分析完成后当前表格应有第一行")
        assert row.text() == "iron"
        assert "_source_region" not in win._analyses[id(a)]
    finally:
        predictor.release.set()
        if isValid(worker):  # 界面已回收线程对象时同样说明线程已结束，不必再等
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


def test_busy_import_is_rejected_and_close_waits_for_safe_completion(job_window, tmp_path, monkeypatch):
    from PySide6.QtGui import QCloseEvent
    from PySide6.QtWidgets import QFileDialog

    win = job_window
    predictor = ControlledPredictor()
    call(win._start_worker, predictor, win._regions[0])
    # 对话框一律替换：守卫一旦失效，真实的打开会话对话框会一直等用户，用例挂起而不是失败
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    try:
        assert predictor.started.wait(2)
        call(win.load_file, tmp_path / "unrelated.csv")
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


def test_a_failing_test_leaves_no_running_thread_to_abort_the_process(tmp_path):
    """析构运行中的 QThread 是 Qt 的致命错误：整个进程中止，运行器拿不到任何证据。用例失败时
    遗留的线程由 conftest 在拆除阶段停稳，这里在子进程里真的这样失败三次：线程没有父对象、
    父对象是只有局部变量持有的 QObject、父对象是主窗口。"""
    # 子进程自带 pytest.ini：没有配置文件时 pytest 9 把调用目录当作根目录，并逐级收集
    # %TEMP% 的所有上级目录，其他程序在那里增删条目就会让收集报 FileNotFoundError。
    root = tmp_path / "demo"
    (root / "tests").mkdir(parents=True)
    (root / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (root / "tests" / "test_demo.py").write_text(
        "import time\n"
        "import autoxps._prelude  # noqa: F401\n"
        "import pytest\n"
        "from PySide6.QtCore import QObject, QThread\n"
        "from PySide6.QtWidgets import QApplication\n"
        "from autoxps.core.model import XPSRegion\n"
        "from autoxps.gui.main_window import MainWindow\n"
        "from autoxps.gui.workers import AnalysisWorker\n"
        "class Sleeping:\n"
        "    library = None\n"
        "    def predict(self, region, n_mc=20):\n"
        "        for _ in range(5000):  # 睡到被打断为止\n"
        "            if QThread.currentThread().isInterruptionRequested():\n"
        "                raise RuntimeError('interrupted')\n"
        "            time.sleep(.01)\n"
        "@pytest.fixture(scope='module')\n"
        "def app():\n"
        "    return QApplication.instance() or QApplication([])\n"
        "def start(parent=None):\n"
        "    worker = AnalysisWorker(Sleeping(), XPSRegion('r', [1., 2., 3.], [1., 2., 1.]), parent=parent)\n"
        "    worker.start()\n"
        "    time.sleep(.2)\n"
        "    assert worker.isRunning()\n"
        "    assert False, '线程仍在运行时用例失败'\n"
        "def test_unparented(app):\n"
        "    start()\n"
        "def test_parented_to_an_object_only_a_local_variable_holds(app):\n"
        "    start(QObject())\n"
        "def test_parented_to_a_window(app):\n"
        "    start(MainWindow())\n",
        encoding="utf-8",
    )
    # 子进程跑本进程导入的那份源码（隔离变异运行器下是快照）；测试目录排在最前，`-p conftest` 才找得到。
    env = child_environment(PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    env["PYTHONPATH"] = os.pathsep.join([str(TESTS), env["PYTHONPATH"]])
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "conftest",
         "-c", str(root / "pytest.ini"), str(root / "tests")],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240,
        env=env,
        cwd=root,
    )
    output = run.stdout + run.stderr
    assert re.search(r"^3 failed in ", run.stdout, re.MULTILINE), output  # 三个用例都是失败（断言）
    assert run.returncode == 1, output  # 进程正常结束，没有被 Qt 中止
    assert len(re.findall(r"^E\s+AssertionError: 线程仍在运行时用例失败$", output, re.MULTILINE)) == 3, output
    assert "QThread: Destroyed" not in output, output
    assert "Error calling Python override" not in output and "ERROR at" not in output, output
