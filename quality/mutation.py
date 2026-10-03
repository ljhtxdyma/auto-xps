"""Mutation testing in disposable snapshots, with assertion-only kill evidence."""
from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import venv
from pathlib import Path

TIMEOUT_SECONDS = 300
IGNORED = {".git", ".venv", "build", "dist", "__pycache__", ".pytest_cache",
           ".coverage", ".coverage.json", "htmlcov", "mutants", ".serena"}


def _ignore(directory, names):
    ignored = set(names) & IGNORED
    if Path(directory).name == "data":
        ignored |= set(names) & {"datasets"}
    return ignored


def _contained(path, root):
    return Path(path).resolve().is_relative_to(Path(root).resolve())


def _copy_project(root, snapshot):
    # Links/junctions may point back into the live checkout. Never follow them.
    for directory, folders, files in os.walk(root, followlinks=False):
        ignored = _ignore(directory, folders + files)
        folders[:] = [name for name in folders if name not in ignored]
        for name in folders + [name for name in files if name not in ignored]:
            path = Path(directory) / name
            if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
                raise ValueError(f"Snapshot refuses linked input: {path}")
    shutil.copytree(root, snapshot, ignore=_ignore)
    # CMD entry tests need a local interpreter. Dependencies remain read-only;
    # source imports are explicitly pinned and verified by the child process.
    environment = snapshot / ".venv"
    venv.EnvBuilder(with_pip=False).create(environment)
    packages = environment / ("Lib/site-packages" if os.name == "nt" else
                              f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages")
    packages.mkdir(parents=True, exist_ok=True)
    (packages / "mutation_dependencies.pth").write_text(sysconfig.get_path("purelib") + "\n", encoding="utf-8")


def _source_modules(root, cfg, files):
    modules = {}
    for file in files:
        relative = Path(file).resolve().relative_to(root)
        for folder in cfg["paths"]["src_dirs"]:
            source = root / folder
            if _contained(root / relative, source):
                parts = list((root / relative).relative_to(source).with_suffix("").parts)
                if parts[-1] == "__init__":
                    parts.pop()
                if parts and all(part.isidentifier() for part in parts):
                    modules[".".join(parts)] = relative.as_posix()
                break
        else:
            raise ValueError(f"Mutation target outside configured sources: {file}")
    if len(modules) != len(files):
        raise ValueError("Every mutation target must identify a unique importable module")
    return modules


def _run_child(runner, snapshot, request, timeout):
    request_path = snapshot.parent / "request.json"
    output_path = snapshot.parent / "result.json"
    output_path.unlink(missing_ok=True)
    request_path.write_text(json.dumps(dict(request, output=str(output_path))), encoding="utf-8")
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
                       PYTHONIOENCODING="utf-8", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTEST_ADDOPTS", "COVERAGE_PROCESS_START"):
        environment.pop(key, None)
    try:
        process = subprocess.run([sys.executable, "-I", "-B", str(runner), "--child", str(request_path)],
                                 cwd=snapshot, env=environment, capture_output=True,
                                 text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": "infrastructure_error", "errors": [f"Timed out after {timeout} seconds"]}
    try:
        result = json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"status": "infrastructure_error", "errors": [f"Missing/invalid child evidence: {exc}",
                                                                 process.stderr[-2000:]]}
    if process.returncode != result.get("exit_code"):
        return {"status": "infrastructure_error", "errors": ["Process/evidence exit codes disagree"]}
    return result


def run_isolated(root, cfg, files, make_mutants, timeout=TIMEOUT_SECONDS):
    root = Path(root).resolve()
    files = [Path(file).resolve() for file in files]
    if not files:
        return {"passed": False, "errors": ["No mutation targets"], "mutants": []}
    try:
        modules = _source_modules(root, cfg, files)
        mutations = [(file.relative_to(root), label, code) for file in files
                     for label, code in make_mutants(file.read_text(encoding="utf-8"))]
        if not mutations:
            return {"passed": False, "errors": ["No mutations generated"], "mutants": []}
        with tempfile.TemporaryDirectory(prefix="autoxps-mutation-") as temporary:
            container = Path(temporary)
            snapshot = container / "project"
            _copy_project(root, snapshot)
            runner = container / "runner.py"
            shutil.copyfile(Path(__file__), runner)
            request = {"root": str(snapshot), "config": cfg, "modules": modules}
            baseline = _run_child(runner, snapshot, request, timeout)
            report = {"passed": False, "baseline": baseline, "errors": [], "mutants": []}
            if baseline.get("status") != "passed":
                report["errors"].append("Isolated baseline did not pass")
                return report
            for relative, label, code in mutations:
                target = snapshot / relative
                original = target.read_bytes()
                try:
                    target.write_text(code, encoding="utf-8")
                    outcome = _run_child(runner, snapshot, request, timeout)
                finally:
                    target.write_bytes(original)
                result = dict(outcome, file=relative.as_posix(), mutation=label)
                report["mutants"].append(result)
                print(f"  [{result['status']}] {relative}: {label}", flush=True)
                if result["status"] == "infrastructure_error":
                    report["errors"].append(f"Mutation infrastructure failed: {relative}: {label}")
                    break
            report["passed"] = (not report["errors"] and len(report["mutants"]) == len(mutations)
                                and all(row["status"] == "killed" for row in report["mutants"]))
            return report
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"passed": False, "errors": [f"{type(exc).__name__}: {exc}"], "mutants": []}


class Evidence:
    def __init__(self):
        self.collected = 0
        self.passed = 0
        self.assertions = []
        self.errors = []

    def pytest_collection_finish(self, session):
        self.collected = len(session.items)

    def pytest_collectreport(self, report):
        if report.failed:
            self.errors.append(f"Collection failed: {report.nodeid}")

    def pytest_runtest_makereport(self, item, call):
        if call.excinfo is not None:
            if call.when == "call" and issubclass(call.excinfo.type, AssertionError):
                self.assertions.append(item.nodeid)
            elif not issubclass(call.excinfo.type, (KeyboardInterrupt,)):
                # Skip/xfail are neither a kill nor infrastructure failure.
                if call.excinfo.type.__module__ != "_pytest.outcomes":
                    self.errors.append(f"{call.when} error: {item.nodeid}: {call.excinfo.typename}")

    def pytest_runtest_logreport(self, report):
        if report.when == "call" and report.passed:
            self.passed += 1


def _verify_imports(root, modules):
    origins, errors = {}, []
    prefixes = {name.split(".")[0] for name in modules}
    # Include every source package and local vendored package, not just targets.
    for folder in (root / "src", root):
        if folder.is_dir():
            prefixes.update(path.name for path in folder.iterdir()
                            if path.is_dir() and (path / "__init__.py").is_file())
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] not in prefixes:
            continue
        origin = getattr(module, "__file__", None)
        if origin:
            origins[name] = str(Path(origin).resolve())
            if not _contained(origin, root):
                errors.append(f"Import escaped snapshot: {name}: {origin}")
    for name, relative in modules.items():
        if origins.get(name) != str((root / relative).resolve()):
            errors.append(f"Target module not loaded from snapshot: {name}")
    return origins, errors


def child(request):
    root = Path(request["root"]).resolve()
    cfg = request["config"]
    paths = [str((root / folder).resolve()) for folder in cfg["paths"]["src_dirs"]] + [str(root)]
    sys.path[:0] = paths
    evidence = Evidence()
    result = {"status": "infrastructure_error", "exit_code": 3, "errors": []}
    try:
        if "autoxps" in {name.split(".")[0] for name in request["modules"]}:
            importlib.import_module("autoxps._prelude")
        for module in request["modules"]:
            importlib.import_module(module)
        import pytest
        code = int(pytest.main(["-q", "-p", "no:cacheprovider", "-o", "addopts=",
                               *cfg["paths"]["test_dirs"]], plugins=[evidence]))
        origins, errors = _verify_imports(root, request["modules"])
        errors.extend(evidence.errors)
        if code not in (0, 1):
            errors.append(f"Pytest infrastructure exit code: {code}")
        if evidence.collected == 0 or evidence.passed + len(evidence.assertions) == 0:
            errors.append("No executed tests")
        result.update(exit_code=code, errors=errors, imports=origins, collected=evidence.collected,
                      passed_tests=evidence.passed, assertion_failures=evidence.assertions)
        if not errors:
            if code == 0 and not evidence.assertions:
                result["status"] = "passed"
            elif code == 1 and evidence.assertions:
                result["status"] = "killed"
            else:
                result["errors"].append("Test failure lacks assertion evidence")
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    Path(request["output"]).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(child(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))))
