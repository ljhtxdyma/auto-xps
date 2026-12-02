"""候选收尾与正式桌面入口相互独立；路径不得变成 PowerShell 代码。"""
import importlib.util
from pathlib import Path

import pytest
from contracts import call, raises


@pytest.fixture
def finalize(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1] / "scripts/finalize_dist.py"
    spec = importlib.util.spec_from_file_location("finalize_distribution_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path / "repo"
    assets = root / "scripts/dist_assets"
    assets.mkdir(parents=True)
    (assets / "使用说明.txt").write_text("完整说明", encoding="utf-8")
    (assets / "创建桌面快捷方式.bat").write_text("@echo off", encoding="utf-8")
    (root / "data/assets").mkdir(parents=True)
    (root / "data/assets/app.ico").write_bytes(b"test-icon")
    (root / "LICENSE").write_bytes(b"license text\nwith original bytes\r\n")
    (root / "LICENSE-NOTICES.md").write_text("attribution", encoding="utf-8")
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "ASSETS", assets)
    return module


def candidate(tmp_path):
    folder = tmp_path / "candidate 'quoted' & data"
    folder.mkdir()
    (folder / "AutoXPS.exe").write_bytes(b"candidate-exe")
    return folder


def test_candidate_finalize_leaves_shortcut_untouched(finalize, tmp_path, monkeypatch):
    target = candidate(tmp_path)
    calls = []
    monkeypatch.setattr(finalize, "make_desktop_shortcut", lambda path: calls.append(path))
    assert finalize.main(["--target-dir", str(target), "--skip-shortcut"]) == 0
    assert calls == []
    assert (target / "AutoXPS.exe").read_bytes() == b"candidate-exe"
    assert (target / "app.ico").read_bytes() == b"test-icon"
    assert (target / "使用说明.txt").read_text(encoding="utf-8") == "完整说明"
    assert (target / "LICENSE-NOTICES.md").read_text() == "attribution"
    assert (target / "LICENSE").read_bytes() == (finalize.ROOT / "LICENSE").read_bytes()


def test_finalize_uses_selected_target_for_shortcut(finalize, tmp_path, monkeypatch):
    target = candidate(tmp_path)
    calls = []
    monkeypatch.setattr(finalize, "make_desktop_shortcut", lambda path: calls.append(path))
    finalize.main(["--target-dir", str(target)])
    assert calls == [target]


def test_missing_exe_does_not_create_destination(finalize, tmp_path):
    target = tmp_path / "missing"
    raises(ValueError, finalize.copy_dist_assets, target, match="缺少")
    assert not target.exists()


def test_missing_companion_does_not_half_update_candidate(finalize, tmp_path):
    target = candidate(tmp_path)
    (finalize.ASSETS / "unexpected-directory").mkdir()
    raises(ValueError, finalize.copy_dist_assets, target, match="非文件")
    assert sorted(p.name for p in target.iterdir()) == ["AutoXPS.exe"]


def test_missing_license_does_not_half_update_existing_candidate(finalize, tmp_path):
    target = candidate(tmp_path)
    (target / "LICENSE").write_bytes(b"previous license")
    (target / "app.ico").write_bytes(b"previous icon")
    before = {p.name: p.read_bytes() for p in target.iterdir()}
    (finalize.ROOT / "LICENSE").unlink()
    raises(ValueError, finalize.copy_dist_assets, target, match="缺失")
    assert {p.name: p.read_bytes() for p in target.iterdir()} == before


@pytest.mark.parametrize("asset", ["AutoXPS.exe", "app.ico"])
def test_shortcut_requires_complete_assets(finalize, tmp_path, monkeypatch, asset):
    target = candidate(tmp_path)
    (target / "app.ico").write_bytes(b"icon")
    (target / asset).unlink()
    def refuse(*args, **kwargs):
        raise AssertionError("不完整候选不得改入口")  # 不用 pytest.fail：运行器只认 AssertionError

    monkeypatch.setattr(finalize.subprocess, "run", refuse)
    raises(ValueError, finalize.make_desktop_shortcut, target, match="必须有")


def test_shortcut_quotes_literal_path_without_deleting_old_link(finalize, tmp_path, monkeypatch):
    target = candidate(tmp_path)
    (target / "app.ico").write_bytes(b"icon")
    calls = []
    monkeypatch.setattr(finalize.subprocess, "run", lambda args, **kw: calls.append((args, kw)))
    finalize.make_desktop_shortcut(target)
    args, options = calls[0]
    assert options == {"check": True}
    assert args[:4] == ["powershell", "-NoProfile", "-NonInteractive", "-Command"]
    assert call(finalize._ps_literal, target / "AutoXPS.exe") in args[4]
    assert "''quoted''" in args[4]
    assert "Remove-Item" not in args[4]
    assert "Bypass" not in args


def test_shortcut_launch_failure_propagates(finalize, tmp_path, monkeypatch):
    target = candidate(tmp_path)
    (target / "app.ico").write_bytes(b"icon")
    def denied(*args, **kwargs):
        raise PermissionError("shortcut write denied")
    monkeypatch.setattr(finalize.subprocess, "run", denied)
    raises(PermissionError, finalize.make_desktop_shortcut, target, match="denied")


def test_portable_shortcut_keeps_path_in_environment():
    script = Path(__file__).resolve().parents[1] / "scripts/dist_assets/创建桌面快捷方式.bat"
    text = script.read_text(encoding="utf-8")
    assert 'set "AUTOXPS_SHORTCUT_ROOT=%~dp0"' in text
    command = call(next, (line for line in text.splitlines() if line.startswith("powershell ")))
    assert "$env:AUTOXPS_SHORTCUT_ROOT" in command
    assert "%~" not in command and "Bypass" not in command
    assert "AUTOXPS_SHORTCUT_EXIT=%ERRORLEVEL%" in text
