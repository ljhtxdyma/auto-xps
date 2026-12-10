"""GUI 入口：``python -m autoxps [数据文件…]``。

启动时序（开场画面必须真的被看见）：

1. ``_compat.harden_six``（轻量，先于一切第三方导入，解掉 shiboken×six）；
2. QApplication + 窗口图标 + **开场画面立即上屏**（``splash.show()``）；
3. 此时才 ``import autoxps._prelude``（torch 等重依赖，冷启动数秒），
   画面底部同步显示"正在加载科学计算栈…"；
4. 主窗口构建、显示；开场画面保底停留 ``_SPLASH_MIN_S`` 后收起。

``AUTOXPS_PROBE``/``AUTOXPS_EXIT_AFTER_SHOW`` 为打包自检钩子。
"""
from __future__ import annotations

import os
import sys
import time
import weakref

_SPLASH_MIN_S = 3.0  # 开场画面保底停留时长（秒，用户要求 ≥3s）

_WINDOW_REF: "weakref.ReferenceType | None" = None  # 异常钩子反馈通道（弱引用防泄漏）


def _install_excepthook() -> None:
    """全局异常钩子：任何未捕获异常 → 状态栏+日志（窗口化 exe 无 stderr 可见性）。

    PySide6 的槽内异常默认只打印 traceback（无控制台的打包版即"静默失败"）；
    装钩子后统一转为用户可见反馈，程序继续运行。
    """
    _DEFAULT_HOOK = sys.excepthook

    def hook(exc_type, exc, tb):
        import traceback

        detail = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            sys.stderr.write(detail)
        except Exception:  # noqa: BLE001 —— stderr 可能不存在（windowed）
            pass
        win = _WINDOW_REF() if _WINDOW_REF is not None else None
        if win is not None:
            win._feedback(f"[内部错误] {exc_type.__name__}: {exc}")
            win._log_line(detail.rstrip())  # 完整回溯进处理记录（窗口版看不到 stderr）
        else:
            _DEFAULT_HOOK(exc_type, exc, tb)

    sys.excepthook = hook


def _apply_window_icon(app) -> None:
    """窗口/任务栏图标（data/assets/app.ico，缺省时静默跳过）。"""
    from PySide6.QtGui import QIcon

    from autoxps.paths import asset_path

    icon = QIcon(str(asset_path("app.ico")))
    if not icon.isNull():
        app.setWindowIcon(icon)


def _hold_splash(started: float, minimum: float = _SPLASH_MIN_S) -> None:
    """开场画面至少停留 minimum 秒，期间保持事件循环响应。"""
    from PySide6.QtWidgets import QApplication

    while time.perf_counter() - started < minimum:
        QApplication.processEvents()
        time.sleep(0.02)


def _write_probe(path: str, window=None, splash_seconds: float | None = None) -> dict:
    """打包自检：落盘冻结态路径解析与数据加载结果，供验收脚本断言。"""
    import json

    from autoxps.paths import app_root, asset_path, data_path
    from autoxps.runtime_probe import fingerprint_regions

    def ok(p):  # 存在性检查（目录或文件）
        return p.exists()

    report = {
        "frozen": bool(getattr(sys, "frozen", False)),
        "root": str(app_root()),
        "splash": ok(asset_path("splash.png")),
        "icon": ok(asset_path("app.ico")),
        "refs": ok(data_path("references")),
        "model": ok(data_path("models", "co2p")),
        "kb": ok(data_path("knowledge", "元素XPS知识库.md")),
        "loaded": len(window._regions) if window is not None else 0,
        "imports": fingerprint_regions(window._regions if window is not None else []),
        "maximized": bool(window is not None and window.isMaximized()),
    }
    if splash_seconds is not None:
        report["splash_ms"] = round(splash_seconds * 1000.0)
    report["passed"] = all(report[key] for key in ("splash", "icon", "refs", "model", "kb"))
    _add_runtime_probe(report)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    return report


def _add_runtime_probe(report: dict) -> None:
    if os.environ.get("AUTOXPS_VERIFY_RUNTIME") != "1":
        return
    from autoxps.runtime_probe import collect_runtime_checks

    report["runtime"] = collect_runtime_checks()
    report["passed"] = bool(report["passed"] and report["runtime"]["passed"])


def main() -> None:
    from autoxps._compat import harden_six

    harden_six()  # shiboken×six 兼容垫片（先于 PySide6 与科学栈）
    _install_excepthook()

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)
    _apply_window_icon(app)

    from autoxps.gui.splash import AutoXPSSplash

    splash = AutoXPSSplash()
    splash.show()  # 开场画面第一时间上屏
    splash_t0 = time.perf_counter()
    splash.show_message("正在加载科学计算栈…")

    import autoxps._prelude  # noqa: F401 —— torch/pandas/lmfit/matplotlib（画面已就位）

    splash.show_message("加载界面…")
    from autoxps.gui.main_window import MainWindow
    from autoxps.gui.theme import apply_theme

    apply_theme(app)
    window = MainWindow()
    global _WINDOW_REF
    _WINDOW_REF = weakref.ref(window)  # 异常钩子把未捕获异常反馈到界面

    splash.show_message("就绪")
    for path in sys.argv[1:]:  # python -m autoxps 数据.json …
        window.load_file(path)
    # showMaximized：随当前屏幕分辨率/缩放自适应；Windows 原生最大化
    # 遵守工作区（availableGeometry），不会遮挡任务栏
    window.showMaximized()
    _hold_splash(splash_t0)  # 保底停留：冷热启动都能看清开场画面
    splash_seconds = time.perf_counter() - splash_t0
    splash.finish(window)
    _post_show(window, splash_seconds)
    sys.exit(app.exec())


def _post_show(window, splash_seconds: float) -> None:
    """显示完成后的退出路径：自检探针 / 冒烟钩子 / 正常事件循环。"""
    probe = os.environ.get("AUTOXPS_PROBE")
    if probe:  # 打包自检：写出资产解析结果后退出
        report = _write_probe(probe, window, splash_seconds)
        sys.exit(0 if report["passed"] else 1)
    if os.environ.get("AUTOXPS_EXIT_AFTER_SHOW"):  # 冷启动冒烟测试钩子
        sys.exit(0)


if __name__ == "__main__":
    main()
