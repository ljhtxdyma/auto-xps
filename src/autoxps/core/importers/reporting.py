"""列表兼容的导入结果；诊断必须在 list/extend 等转换前读取。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from autoxps.core.model import XPSRegion


@dataclass(frozen=True)
class ImportIssue:
    path: str
    code: str
    severity: str
    message: str


class ImportResult(list[XPSRegion]):
    """成功光谱、实际叶文件和逐文件诊断，不对区域或循环去重。"""

    def __init__(self, regions=(), *, issues=(), imported_files=()):
        super().__init__(regions)
        self.issues: list[ImportIssue] = list(dict.fromkeys(issues))
        self.imported_files: list[str] = list(dict.fromkeys(imported_files))

    def add_issue(self, path, code: str, severity: str, message: str) -> None:
        issue = ImportIssue(str(Path(path).resolve()), code, severity, message)
        if issue not in self.issues:
            self.issues.append(issue)

    def merge(self, result: ImportResult) -> None:
        self.extend(result)
        self.imported_files = list(dict.fromkeys([*self.imported_files, *result.imported_files]))
        self.issues = list(dict.fromkeys([*self.issues, *result.issues]))

    def summary(self) -> str:
        failed = {issue.path for issue in self.issues if issue.severity == "error"}
        skipped = {issue.path for issue in self.issues if issue.severity == "info"}
        warnings = sum(issue.severity == "warning" for issue in self.issues)
        return (f"成功 {len(self.imported_files)} 文件 / {len(self)} 条谱；"
                f"失败 {len(failed)}；跳过 {len(skipped)}；提示 {warnings}")


class ImportFailure(ValueError):
    """全部失败时仍保留每个文件的原因，兼容原 ValueError 接口。"""

    def __init__(self, message: str, report: ImportResult):
        super().__init__(message)
        self.report = report


def reported_file(regions: list[XPSRegion], path: Path) -> ImportResult:
    result = ImportResult(regions, imported_files=[str(path.resolve())])
    for region in regions:
        _collect_warnings(result, region, path)
    return result


def _collect_warnings(result: ImportResult, region: XPSRegion, path: Path) -> None:
    source = region.meta.get("source_path") or region.meta.get("source") or path
    for key in ("axis_warning", "identity_warning", "import_warning", "legacy_warning"):
        value = region.meta.get(key)
        if value:
            result.add_issue(source, key, "warning", str(value))
    warnings = region.meta.get("import_warnings", [])
    if isinstance(warnings, str):
        warnings = [warnings]
    for warning in warnings:
        if warning:
            result.add_issue(source, "import_warning", "warning", str(warning))
