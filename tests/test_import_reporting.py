"""混合格式、逐文件失败与可追溯性：不以区域数代替完整数组核验。"""
import hashlib
import shutil
import struct
from pathlib import Path
from types import SimpleNamespace
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile, ZipFile

import numpy as np
import pytest

from autoxps.core import importers
from autoxps.core.context import sample_key
from autoxps.core.importers.reporting import ImportFailure, ImportIssue, ImportResult, reported_file
from autoxps.core.model import XPSRegion
from autoxps.runtime_probe import fingerprint_regions
from contracts import call, raises, require

DATA = Path(__file__).parent / "data"


def csv(path):
    path.write_text("283,12\n284,90\n285,30\n", encoding="utf-8")
    return path


def region(**meta):
    return call(XPSRegion, "C1s", [283, 284, 285], [12, 90, 30], meta=meta)


def test_mixed_directory_keeps_all_formats_arrays_and_separate_identity(tmp_path):
    source_files = [DATA / "thermo3/Ni2p Scan.VGD", DATA / "Co_references.vms",
                    DATA / "phi_native/SnO2_10nm.spe", DATA / "kratos_dset/KratosDSET.dset"]
    group = tmp_path / "3/Group"
    group.mkdir(parents=True)
    paths = [csv(group / "C1s.csv")]
    for source in source_files:
        paths.append(Path(shutil.copy2(source, group / source.name)))
    expected = []
    for path in sorted(paths):
        expected.extend(call(importers.sniff_and_import, path))
    actual = call(importers.sniff_and_import, tmp_path)
    assert isinstance(actual, list) and isinstance(actual, ImportResult)
    assert len(actual) == 9
    for left, right in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(left.be, right.be)
        np.testing.assert_array_equal(left.counts, right.counts)
        assert left.meta["source_path"] == right.meta["source_path"]
        assert call(sample_key, left) == call(sample_key, right)
        assert left.meta["import_source"] == str(tmp_path.resolve())
    assert call(next, (r.name for r in actual if r.meta.get("origin") == "Thermo VGD")) == "P3·Ni2p"
    assert actual.imported_files == [str(path.resolve()) for path in sorted(paths)]


def test_multiframe_phi_never_deduplicates_same_source_or_names():
    result = call(importers.sniff_and_import, DATA / "phi_native/SnO2_10nm_1.pro")
    assert len(result) == 84 and len(result.imported_files) == 1
    assert len({r.name for r in result}) < len(result)
    assert len({r.meta["sample_id"] for r in result}) == 21


@pytest.mark.parametrize("mode", ["nonzip", "missing_manifest", "malformed_xml"])
def test_bad_workbooks_are_reported_without_losing_valid_csv(tmp_path, mode):
    path = tmp_path / "broken.xlsx"
    if mode == "nonzip":
        path.write_bytes(b"not a workbook")
    else:
        with ZipFile(path, "w") as archive:
            if mode == "malformed_xml":
                archive.writestr("[Content_Types].xml", "<broken")
    csv(tmp_path / "C1s.csv")
    result = call(importers.sniff_and_import, tmp_path)
    assert len(result) == 1
    failures = [issue for issue in result.issues if issue.severity == "error"]
    assert len(failures) == 1 and failures[0].path == str(path)
    assert "失败 1" in result.summary()


@pytest.mark.parametrize("member", ["[Content_Types].xml", "xl/workbook.xml", "xl/worksheets/sheet1.xml"])
def test_corrupt_workbook_releases_owned_stream_even_with_live_exception(tmp_path, monkeypatch, member):
    path = tmp_path / "broken.xlsx"
    with ZipFile(DATA / "Ag_Metal_Avantage.xlsx") as original, ZipFile(path, "w") as broken:
        for name in original.namelist():
            broken.writestr(name, b"<broken" if name == member else original.read(name))
    streams, original_open = [], Path.open
    def tracked_open(self, *args, **kwargs):
        stream = original_open(self, *args, **kwargs)
        if self == path:
            streams.append(stream)
        return stream
    monkeypatch.setattr(Path, "open", tracked_open)
    failure = raises(ValueError, importers.sniff_and_import, path)
    assert failure.__cause__ is not None  # traceback retained, not GC-dependent cleanup
    assert streams and all(stream.closed for stream in streams)
    destination = tmp_path / "released.xlsx"
    path.rename(destination)  # Also verifies Windows file-lock release in the actual test host.
    assert destination.exists()


@pytest.mark.parametrize("error", [ValueError("bad data"), OSError("locked"),
                                  BadZipFile("archive"), ParseError("xml")])
def test_known_leaf_errors_are_local(tmp_path, monkeypatch, error):
    (tmp_path / "bad.vgd").touch()
    csv(tmp_path / "good.csv")
    def fail(path):
        raise error
    monkeypatch.setitem(importers._EXT_LOADERS, ".vgd", fail)
    result = call(importers.sniff_and_import, tmp_path)
    assert len(result) == 1
    require(result.issues, "读取失败的文件应留下诊断")  # 先断言存在，再取第一条
    assert result.issues[0].message.endswith(str(error))


def test_programmer_error_is_not_reported_as_bad_data(tmp_path, monkeypatch):
    (tmp_path / "bad.vgd").touch()
    csv(tmp_path / "good.csv")
    def fail(path):
        raise RuntimeError("internal regression")
    monkeypatch.setitem(importers._EXT_LOADERS, ".vgd", fail)
    raises(RuntimeError, importers.sniff_and_import, tmp_path, match="internal regression")


def test_all_failed_exposes_complete_report_and_empty_directory_contract(tmp_path):
    empty = raises(ImportFailure, importers.sniff_and_import, tmp_path)
    assert not empty.report and not empty.report.issues
    (tmp_path / "bad.spe").write_bytes(b"bad")
    (tmp_path / "bad.vgd").write_bytes(b"bad")
    (tmp_path / "notes.pdf").write_bytes(b"irrelevant")
    failure = raises(ValueError, importers.sniff_and_import, tmp_path, match="没有可导入")
    assert len(failure.report.issues) == 3
    assert "失败 2；跳过 1" in failure.report.summary()


def test_temp_unknown_and_project_files_have_explicit_skip_reasons(tmp_path):
    csv(tmp_path / "valid.CSV")
    for name in ("._fork.spe", "~$temporary.xlsx", "notes.md", "Experiment.VGX"):
        (tmp_path / name).write_bytes(b"deliberately not parsed")
    result = call(importers.sniff_and_import, tmp_path)
    assert len(result) == 1 and len(result.issues) == 4
    assert {i.code for i in result.issues} == {"temporary_file", "unsupported_format", "project_index"}
    assert all(i.severity == "info" for i in result.issues)


def test_direct_vgx_partial_tree_limits_and_no_duplicate_directory_expansion(tmp_path):
    group = tmp_path / "3/Group"
    group.mkdir(parents=True)
    good = Path(shutil.copy2(DATA / "thermo3/Ni2p Scan.VGD", group / "Ni2p Scan.VGD"))
    (group / "broken.VGD").write_bytes(b"bad")
    csv(tmp_path / "C1s.csv")
    vgx = tmp_path / "Experiment.VGX"
    vgx.write_bytes(bytes.fromhex("d0cf11e0a1b11ae1") + b"\0" * 32)
    result = call(importers.sniff_and_import, vgx)
    assert len(result) == 1 and result[0].name == "P3·Ni2p"
    assert result.imported_files == [str(good)]
    assert result[0].meta["import_source"] == str(vgx)
    assert {i.code for i in result.issues} >= {"read_failed", "vgx_nearby_tree"}
    batch = call(importers.sniff_and_import, tmp_path)
    assert len(batch) == 2 and len(batch.imported_files) == 2
    assert sum(r.name == "P3·Ni2p" for r in batch) == 1


def test_vgx_empty_invalid_and_missing_path(tmp_path):
    path = tmp_path / "empty.vgx"
    path.write_bytes(bytes.fromhex("d0cf11e0a1b11ae1"))
    failure = raises(ImportFailure, importers.sniff_and_import, path)
    require(failure.report.issues, "全部失败的导入应留下诊断")  # 先断言存在，再取第一条
    assert failure.report.issues[0].code == "vgx_nearby_tree"
    path.write_bytes(b"bad")
    raises(ValueError, importers.sniff_and_import, path, match="Avantage")
    raises(FileNotFoundError, importers.sniff_and_import, tmp_path / "missing.csv")


def test_duplicate_real_path_is_skipped_but_distinct_identical_files_retained(tmp_path):
    path = csv(tmp_path / "C1s.csv")
    second = Path(shutil.copy2(path, tmp_path / "C1s-copy.csv"))
    result, seen = call(ImportResult), set()
    call(importers._import_leaf, result, path, tmp_path, seen)
    call(importers._import_leaf, result, tmp_path / "sub/../C1s.csv", tmp_path, seen)
    call(importers._import_leaf, result, second, tmp_path, seen)
    assert len(result) == 2
    require(result.issues, "重复路径应留下诊断")  # 先断言存在，再取第一条
    assert result.issues[0].code == "duplicate_file"
    assert call(sample_key, result[0]) != call(sample_key, result[1])


@pytest.mark.parametrize("suffix", [".txt", ".TXT", ".csv", ".dat", ".asc", ".npl", ".NPL"])
@pytest.mark.parametrize("bom", [b"", b"\xef\xbb\xbf"])
def test_vamas_content_aliases_preserve_complete_arrays(tmp_path, suffix, bom):
    original = DATA / "Co_references.vms"
    path = tmp_path / ("measurement" + suffix)
    path.write_bytes(bom + original.read_bytes().removeprefix(b"\xef\xbb\xbf"))
    expected = call(importers.sniff_and_import, original)
    actual = call(importers.sniff_and_import, path)
    assert len(actual) == len(expected)
    for left, right in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(left.be, right.be)
        np.testing.assert_array_equal(left.counts, right.counts)


def test_unknown_suffix_never_guessed_and_almost_vamas_header_rejected(tmp_path):
    unknown = tmp_path / "data.xyz"
    unknown.write_bytes((DATA / "Co_references.vms").read_bytes())
    raises(ValueError, importers.sniff_and_import, unknown, match="格式")
    malformed = tmp_path / "wrong.txt"
    malformed.write_text("VAMAS unknown protocol\n2 4\n3 5\n", encoding="utf-8")
    raises(ValueError, importers.sniff_and_import, malformed, match="VAMAS 标准标识")


def test_empty_loader_rejected_and_report_not_rewrapped(tmp_path, monkeypatch):
    path = tmp_path / "data.custom"
    path.touch()
    monkeypatch.setitem(importers._EXT_LOADERS, ".custom", lambda path: [])
    raises(ValueError, importers.sniff_and_import, path, match="有效光谱")
    report = call(reported_file, [call(region)], path)
    monkeypatch.setitem(importers._EXT_LOADERS, ".custom", lambda path: report)
    assert call(importers.sniff_and_import, path) is report


def test_warning_dedup_preserves_different_files_messages_and_all_regions(tmp_path):
    first, second = tmp_path / "a.spe", tmp_path / "b.spe"
    regions = [region(axis_warning="轴待确认", identity_warning="身份待确认", legacy_warning="旧格式",
                      import_warning="general", import_warnings=["one", "one", "two", ""]) for _ in range(3)]
    report = call(reported_file, regions, first)
    assert len(report) == 3 and len(report.issues) == 6
    report.merge(call(reported_file, [call(region, axis_warning="轴待确认")], second))
    assert len(report) == 4 and len(report.issues) == 7 and len(report.imported_files) == 2
    report.merge(call(ImportResult, issues=report.issues, imported_files=report.imported_files))
    assert len(report.issues) == 7 and len(report.imported_files) == 2
    assert "提示 7" in report.summary()
    string_warning = call(reported_file, [call(region, source_path=str(second), import_warnings="one")], first)
    assert string_warning.issues == [call(ImportIssue, str(second), "import_warning", "warning", "one")]


def test_dialog_filter_tracks_registry_and_native_formats(monkeypatch):
    monkeypatch.setitem(importers._EXT_LOADERS, ".extra", lambda p: [])
    value = call(importers.file_dialog_filter)
    for suffix in (*importers._TEXT_EXTS, *importers._EXT_LOADERS):
        assert f"*{suffix}" in value
    assert value.endswith("所有文件 (*)")


def test_fingerprint_full_arrays_canonical_byteorder_and_metadata():
    r = call(region, source="original", source_path="actual", sample_id="frame21", counts_unit="counts/s")
    expected = {"name": "C1s", "points": 3,
                "be_sha256": hashlib.sha256(struct.pack("<3d", 283, 284, 285)).hexdigest(),
                "counts_sha256": hashlib.sha256(struct.pack("<3d", 12, 90, 30)).hexdigest(),
                "counts_unit": "counts/s", "source_path": "actual", "sample_id": "frame21"}
    assert call(fingerprint_regions, [r, r]) == [expected, expected]
    r.be = r.be.astype(">f8")
    r.counts = r.counts.astype(">f8")
    assert call(fingerprint_regions, [r])[0] == expected
    r.counts[1] += 1
    assert call(fingerprint_regions, [r])[0]["counts_sha256"] != expected["counts_sha256"]
    r.be[1] += .1
    assert call(fingerprint_regions, [r])[0]["be_sha256"] != expected["be_sha256"]
    assert call(fingerprint_regions, []) == []
    assert call(fingerprint_regions, [call(region, source="fallback")])[0]["source_path"] == "fallback"
    assert call(fingerprint_regions, [call(region)])[0]["counts_unit"] == ""


def test_entry_probe_contains_actual_loaded_array_fingerprints(tmp_path, monkeypatch):
    import autoxps.__main__ as entry
    monkeypatch.delenv("AUTOXPS_VERIFY_RUNTIME", raising=False)
    regions = [call(region), call(region, sample_id="another")]
    window = SimpleNamespace(_regions=regions, isMaximized=lambda: True)
    report = call(entry._write_probe, str(tmp_path / "probe.json"), window, 3.1)
    require("splash_ms" in report, "给定开场时长时探针报告应含 splash_ms")  # 缺这一项时按断言报出，不是 KeyError
    assert report["imports"] == call(fingerprint_regions, regions)
    assert report["loaded"] == 2 and report["splash_ms"] == 3100
