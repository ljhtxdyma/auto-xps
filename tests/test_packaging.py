"""打包支撑回归：冻结路径解析、应用图标资产、开场画面资产、入口钩子。

对应 scripts/make_icon.py、scripts/make_splash.py 与 PyInstaller spec：
资产与路径逻辑任何回退都会在这里被抓住。
"""
from __future__ import annotations

import ast
import json
import re
import struct
import sys
from pathlib import Path

import pytest
from contracts import call, child_environment, raises, require

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "data" / "assets"


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def test_paths_source_layout():
    """源码态：根目录=仓库根，内置默认路径全部真实存在。"""
    from autoxps.paths import app_root, asset_path, data_path

    assert call(app_root) == ROOT
    assert call(data_path, "references").is_dir()
    assert call(data_path, "references-cu2p").is_dir()
    assert call(data_path, "references-fe2p").is_dir()
    assert call(data_path, "models", "co2p").is_dir()
    assert call(data_path, "knowledge", "元素XPS知识库.md").is_file()
    assert call(asset_path, "splash.png") == ASSETS / "splash.png"


def test_paths_frozen_meipass(monkeypatch, tmp_path):
    """PyInstaller onedir 态：根目录落到 sys._MEIPASS。"""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    from autoxps.paths import app_root, asset_path

    assert call(app_root) == tmp_path
    assert call(asset_path, "app.ico") == tmp_path / "data" / "assets" / "app.ico"


def test_paths_frozen_without_meipass(monkeypatch, tmp_path):
    """冻结但无 _MEIPASS（极端兜底）：回落到 exe 所在目录。"""
    exe_dir = tmp_path / "AutoXPS"
    exe_dir.mkdir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    monkeypatch.setattr(sys, "executable", str(exe_dir / "AutoXPS.exe"))
    from autoxps.paths import app_root

    assert call(app_root) == exe_dir


def _ico_sizes(raw: bytes) -> set[int]:
    count = struct.unpack("<H", raw[4:6])[0]
    sizes = set()
    for i in range(count):
        w = raw[6 + 16 * i]
        sizes.add(256 if w == 0 else w)  # 0 编码表示 256
    return sizes


@pytest.mark.parametrize("name", ["app.ico", "icon_source.png", "splash.png", "splash_source.jpg"])
def test_packaging_assets_present(name):
    assert (ASSETS / name).is_file(), f"缺少打包资产 {name}"


def test_migration_dist_assets():
    """迁移配套：使用说明 + 一键快捷方式脚本随仓库分发且指向正确目标。"""
    dist_assets = ROOT / "scripts" / "dist_assets"
    raw = (dist_assets / "使用说明.txt").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "使用说明带 UTF-8 BOM，旧版记事本和 Windows PowerShell 才不显示乱码"
    assert b"\r" not in raw
    txt = raw.decode("utf-8-sig")
    bat = (dist_assets / "创建桌面快捷方式.bat").read_text(encoding="utf-8")
    assert "AutoXPS.exe" in txt and "迁移" in txt
    assert txt.splitlines()[0] == "AutoXPS 使用说明"  # 标题不带日期或版本号
    assert "使用指南" in txt and "F1" in txt, "随程序分发的说明要写出程序内的指南入口"
    assert "AutoXPS.exe" in bat and "Desktop" in bat and "app.ico" in bat


def _shipped_documents() -> set[str]:
    """AutoXPS.spec 里 DOCS 列出的文档（相对仓库根目录）。"""
    for node in ast.parse((ROOT / "AutoXPS.spec").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "DOCS":
            return set(ast.literal_eval(node.value))
    raise AssertionError("AutoXPS.spec 里应有 DOCS 清单")


def _reachable_documents(start: Path) -> set[Path]:
    """从一份文档出发，沿相对链接能到的全部本地文件（外部网址和页内锚点不算）。"""
    seen, pending = set(), [start]
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        for target in re.findall(r"(?<!!)\[[^\]]*\]\(([^)\s]+)", path.read_text(encoding="utf-8")):
            name = target.split("#")[0]
            if re.match(r"[a-z][a-z0-9+.-]*:", name):
                continue
            if name and (path.parent / name).resolve().is_file():
                pending.append((path.parent / name).resolve())
    return seen


def test_documents_shipped_with_the_application_are_exactly_those_the_user_guide_reaches():
    """应用内“使用指南”只读随程序分发的文档：指南沿相对链接能到的文件都要打包，打包的也都用得上。"""
    from autoxps.gui.guide import GUIDE

    reachable = {path.relative_to(ROOT).as_posix() for path in call(_reachable_documents, ROOT / GUIDE)}
    shipped = call(_shipped_documents) | {"LICENSE", "LICENSE-NOTICES.md"}  # 这两份随程序许可另行打包
    assert reachable <= shipped, f"使用指南链接到但没有随程序分发的文档：{sorted(reachable - shipped)}"
    assert shipped <= reachable, f"打包了使用指南到不了的文档：{sorted(shipped - reachable)}"


def test_open_dialog_filter_includes_vgx():
    """打开对话框必须能直接选 Avantage 工程文件（.VGX）。"""
    from autoxps.gui.main_window import _OPEN_FILTER

    for ext in ("*.csv", "*.txt", "*.json", "*.xlsx", "*.vms", "*.vgd", "*.vgx", "*.spe"):
        assert ext in _OPEN_FILTER, f"文件过滤器缺 {ext}"


def test_app_icon_multi_size():
    """图标为合法 ICO 且覆盖小尺寸到大尺寸。"""
    raw = (ASSETS / "app.ico").read_bytes()
    reserved, ico_type, count = struct.unpack("<HHH", raw[:6])
    assert (reserved, ico_type) == (0, 1)
    assert count >= 5
    assert {16, 24, 32, 48, 64, 128, 256} <= _ico_sizes(raw)


def test_splash_asset_is_artwork(qapp):
    """开场画面为 640×400 真图（照片底），而非纯色兜底。"""
    from PySide6.QtGui import QImage

    from autoxps.gui.splash import build_splash_pixmap

    pix = call(build_splash_pixmap)
    assert (pix.width(), pix.height()) == (640, 400)
    img = pix.toImage()
    colors = {
        img.pixel(x, y)
        for y in range(0, 400, 8)
        for x in range(0, 640, 8)
    }
    assert len(colors) > 500, "开场画面颜色过少，疑似退化为纯色兜底"


def test_splash_asset_has_no_scrims():
    """开场画面上下不得出现压暗条/深色底衬（用户明确要求还原干净原画）。"""
    from PIL import Image

    im = Image.open(ASSETS / "splash.png").convert("RGB")
    top = im.crop((0, 0, 640, 6)).resize((1, 1)).getpixel((0, 0))
    bottom = im.crop((0, 394, 640, 400)).resize((1, 1)).getpixel((0, 0))
    chip_zone = im.getpixel((300, 30))  # 旧版深色底衬区域（标题右侧空白处）
    for name, px in (("顶部", top), ("底部", bottom), ("标题区", chip_zone)):
        assert sum(px) / 3 > 100, f"开场画面 {name}存在压暗/深色衬底: {px}"


def test_splash_message_color_adapts(qapp, tmp_path, monkeypatch):
    """进度字色自适应：照片底图深藏青，纯色兜底白。"""
    from autoxps.gui import splash as splash_mod
    from autoxps.gui.splash import AutoXPSSplash

    art = call(AutoXPSSplash)
    assert art._msg_color.name().upper() == "#1D3557"
    art.close()

    monkeypatch.setattr(splash_mod, "_SPLASH_PNG", tmp_path / "missing.png")
    fallback = call(AutoXPSSplash)
    assert fallback._msg_color.name().upper() == "#FFFFFF"
    fallback.close()


def test_main_entry_window_icon(qapp):
    """入口把 app.ico 设为应用图标（任务栏/标题栏可见）。"""
    from autoxps.__main__ import _apply_window_icon

    call(_apply_window_icon, qapp)
    assert not qapp.windowIcon().isNull()


def test_main_entry_probe_report(tmp_path):
    """打包自检探针：源码态写出全真报告（无窗口时 loaded=0）。"""
    from autoxps.__main__ import _write_probe

    out = tmp_path / "probe.json"
    call(_write_probe, str(out))
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["frozen"] is False
    assert report["root"] == str(ROOT)
    assert report["loaded"] == 0
    for key in ("splash", "icon", "refs", "model", "kb"):
        assert report[key] is True, f"探针字段 {key} 应为真"


def test_main_entry_probe_subprocess_with_file(tmp_path):
    """子进程探针：带数据文件冷启动，断言退出码 0 且文件真的被加载。"""
    import subprocess
    import sys as _sys

    data = tmp_path / "s.csv"
    data.write_text("780.0,100\n780.5,260\n781.0,120\n", encoding="utf-8")
    probe = tmp_path / "probe.json"
    # 子进程跑本进程导入的那份源码（隔离变异运行器下是快照），不是可编辑安装指向的工作区
    env = child_environment(
        AUTOXPS_PROBE=str(probe),
        AUTOXPS_VERIFY_RUNTIME="1",
        QT_QPA_PLATFORM="offscreen",
    )
    try:
        proc = subprocess.run(
            [_sys.executable, "-m", "autoxps", str(data)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            cwd=ROOT, env=env, timeout=180,
        )
    except subprocess.TimeoutExpired as expired:
        proc = None
        require(False, f"入口在 {expired.timeout:g} 秒内没有退出（例如开场画面的停留循环没有结束）")
    assert proc.returncode == 0, proc.stderr[-2000:]
    require(probe.is_file(), "入口应写出探针报告")  # 入口没有真的启动时在这里报出，不是 FileNotFoundError
    report = json.loads(probe.read_text(encoding="utf-8"))
    for key in ("frozen", "passed", "loaded", "maximized", "splash_ms", "runtime"):
        require(key in report, f"探针报告应含 {key}")  # 缺项时按断言报出，不是 KeyError
    assert report["frozen"] is False
    assert report["passed"] is True
    assert report["runtime"]["passed"] is True
    assert set(report["runtime"]["checks"]) == {
        "model_co2p", "model_cu2p", "model_fe2p", "knowledge", "vamas", "nap",
    }
    assert report["splash"] is True and report["icon"] is True
    assert report["loaded"] >= 1, "入口应把命令行数据文件加载进主窗口"
    assert report["maximized"] is True, "主窗口应自适应最大化显示"
    assert 2950 <= report["splash_ms"] < 60000, (
        "开场画面应保底可见 ≥3s，且时长是真实差值（非溢出/错算）"
    )


def test_probe_mode_exit_code_and_verdict_combination(monkeypatch, tmp_path):
    """探针模式的退出码是验收脚本的依据：报告通过才写 0，否则写 1。判定要求资产与运行环境检查
    都通过——运行环境通过不能抵消资产缺失，资产齐全也不能抵消运行环境失败。"""
    from autoxps import __main__ as entry
    from autoxps import runtime_probe

    monkeypatch.setenv("AUTOXPS_PROBE", str(tmp_path / "probe.json"))
    monkeypatch.setattr(entry, "_write_probe", lambda path, window, seconds: {"passed": True})
    assert raises(SystemExit, entry._post_show, None, .1).code == 0
    monkeypatch.setattr(entry, "_write_probe", lambda path, window, seconds: {"passed": False})
    assert raises(SystemExit, entry._post_show, None, .1).code == 1
    monkeypatch.setenv("AUTOXPS_VERIFY_RUNTIME", "1")
    monkeypatch.setattr(runtime_probe, "collect_runtime_checks", lambda: {"passed": True})
    report = {"passed": False}
    call(entry._add_runtime_probe, report)
    assert report["passed"] is False
    monkeypatch.setattr(runtime_probe, "collect_runtime_checks", lambda: {"passed": False})
    report = {"passed": True}
    call(entry._add_runtime_probe, report)
    assert report["passed"] is False
    monkeypatch.delenv("AUTOXPS_VERIFY_RUNTIME")
    report = {"passed": False}
    call(entry._add_runtime_probe, report)
    assert report == {"passed": False}  # 没要求运行环境检查时不改动判定


def test_prelude_hardens_six_for_shiboken():
    """冻结态前置：six 合成导入器带 _path，惰性成员可安全 repr。

    PyInstaller 的 PySide6 rthook 先装 shiboken 检查钩子，dateutil 的
    six.moves 惰性成员被 inspect 时走 3.12.0 命名空间 repr 分支。
    """
    import six

    from autoxps import _prelude  # noqa: F401

    assert _prelude.__name__ == "autoxps._prelude"
    assert hasattr(six._SixMetaPathImporter, "_path")
    from six.moves import _thread

    assert "_thread" in repr(_thread)


def test_splash_construct_shows_itself(qapp):
    """开场画面构造即上屏——曾经"建了没 show"导致画面全程不可见。"""
    from autoxps.gui.splash import AutoXPSSplash

    splash = call(AutoXPSSplash)
    assert splash.isVisible()
    splash.close()


def test_hold_splash_minimum_duration(qapp):
    """保底停留：不少于 minimum，也不明显超出（防常量漂移）。"""
    import time as _time

    from autoxps.__main__ import _hold_splash

    t0 = _time.perf_counter()
    call(_hold_splash, t0 - 0.01, minimum=0.15)
    elapsed = _time.perf_counter() - t0
    assert 0.14 <= elapsed < 0.5


def test_hold_splash_default_three_seconds(qapp):
    """默认保底恰为 3s（用户要求 ≥3s）：started 已过 2.95s 时不得再等 1s+。"""
    import time as _time

    from autoxps.__main__ import _SPLASH_MIN_S, _hold_splash

    assert _SPLASH_MIN_S == 3.0
    t0 = _time.perf_counter()
    call(_hold_splash, t0 - 2.95)
    elapsed = _time.perf_counter() - t0
    assert elapsed < 0.5


def test_excepthook_branches_no_window_and_bad_stderr(qapp, monkeypatch, preserved_entry_globals):
    """钩子两分支：无窗口走默认链路；stderr 不可写不崩（windowed exe 场景）。"""
    import sys

    from autoxps import __main__ as entry

    entry._WINDOW_REF = None
    call(entry._install_excepthook)

    class _Boom:
        def write(self, *_a):
            raise OSError("no stderr")

        def flush(self):
            pass

    with monkeypatch.context() as isolated_stderr:
        isolated_stderr.setattr(sys, "stderr", _Boom())
        sys.excepthook(ValueError, ValueError("quiet"), None)  # 不得抛出


def test_theme_font_injection_offscreen(qapp):
    """字体健壮性：平台字体目录为空时显式注入中文字体文件（离屏截图曾全 tofu）。"""
    from autoxps.gui.theme import resolve_font

    family = call(resolve_font)
    assert family in ("Microsoft YaHei UI", "Microsoft YaHei", "SimHei",
                      "Noto Sans CJK SC"), f"回退到非中文字体: {family}"
