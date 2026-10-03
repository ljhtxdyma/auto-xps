"""阻止宿主PATH及旧PyInstaller缓存污染新发行。"""
import importlib.util
import os
from pathlib import Path

import pytest


@pytest.fixture
def builder():
    source = Path(__file__).resolve().parents[1] / "scripts/build_release.py"
    spec = importlib.util.spec_from_file_location("build_release_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_path_excludes_host_runtime_but_keeps_required_tools(builder, tmp_path):
    env = {"SystemRoot": str(tmp_path / "Windows"), "PATH": str(tmp_path / "host/poppler"),
           "PYTHONPATH": "unrelated", "PYTHONHOME": "unrelated",
           "QT_PLUGIN_PATH": "foreign-qt", "QT_QPA_PLATFORM_PLUGIN_PATH": "foreign-platform",
           "TEMP": str(tmp_path / "temp")}
    original = dict(env)
    clean = builder.clean_build_environment(env, tmp_path / "venv/Scripts/python.exe", tmp_path / "Python312")
    paths = clean["PATH"].split(os.pathsep)
    assert paths == [str(tmp_path / p) for p in ("venv/Scripts", "Python312", "Windows/System32",
                                               "Windows", "Windows/System32/Wbem",
                                               "Windows/System32/WindowsPowerShell/v1.0")]
    assert "poppler" not in clean["PATH"]
    assert not {"PYTHONPATH", "PYTHONHOME", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH"} & clean.keys()
    assert clean["PYTHONNOUSERSITE"] == "1" and clean["TEMP"] == env["TEMP"]
    assert env == original


def test_missing_windows_environment_is_rejected(builder):
    with pytest.raises(ValueError, match="SystemRoot"):
        builder.clean_build_environment({})


@pytest.mark.parametrize("file", [False, True])
def test_existing_build_is_preserved_and_rejected(builder, tmp_path, file):
    target = tmp_path / "old"
    if file:
        target.write_text("old-artifact")
    else:
        target.mkdir()
        (target / "Analysis-00.toc").write_text("old-dll-cache")
    with pytest.raises(ValueError, match="全新"):
        builder._require_fresh_directory(target)
    assert target.exists()


def test_build_runs_patch_then_pyinstaller_with_clean_environment(builder, tmp_path, monkeypatch):
    monkeypatch.setenv("SystemRoot", str(tmp_path / "Windows"))
    monkeypatch.setenv("PATH", str(tmp_path / "poppler"))
    calls = []
    monkeypatch.setattr(builder.subprocess, "run", lambda command, **kw: calls.append((command, kw)))
    output, work = tmp_path / "output", tmp_path / "work"
    assert builder.main(["--distpath", str(output), "--workpath", str(work)]) == 0
    assert calls[0][0][1].endswith("patch_scipy_for_pyinstaller.py")
    assert calls[1][0][1:3] == ["-m", "PyInstaller"]
    assert str(output) in calls[1][0] and str(work) in calls[1][0]
    assert calls[1][1]["check"] is True
    assert "poppler" not in calls[1][1]["env"]["PATH"]


def test_same_output_and_work_are_rejected(builder, tmp_path):
    with pytest.raises(ValueError, match="必须不同"):
        builder.main(["--distpath", str(tmp_path / "same"), "--workpath", str(tmp_path / "same")])


def test_failed_compatibility_patch_stops_before_packaging(builder, tmp_path, monkeypatch):
    monkeypatch.setenv("SystemRoot", str(tmp_path / "Windows"))
    calls = []
    def fail(command, **kwargs):
        calls.append(command)
        raise builder.subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(builder.subprocess, "run", fail)
    with pytest.raises(builder.subprocess.CalledProcessError):
        builder.main(["--distpath", str(tmp_path / "out"), "--workpath", str(tmp_path / "work")])
    assert len(calls) == 1
