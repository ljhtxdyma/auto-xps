"""来源指纹：导入时记录源文件的 SHA-256 与字节数，恢复会话时发现同路径改写。"""
import hashlib
import json
from pathlib import Path

import numpy as np
import openpyxl
import pytest
from PySide6.QtWidgets import QApplication, QFileDialog

from autoxps.core import provenance
from autoxps.core.context import sample_key
from autoxps.core.importers import sniff_and_import
from autoxps.core.model import XPSRegion
from autoxps.core.provenance import BYTES_KEY, SHA256_KEY, changed_sources, file_digest, record_digest
from autoxps.core.session import normalize_state, read_workspace, save_workspace
from autoxps.report.xlsx import export_integrated_report, export_report
from contracts import call, require

ABC_DIGEST = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"  # SHA-256(b"abc")
EMPTY_DIGEST = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
EVERY_DIGIT = "0123456789abcdef" * 4  # 合法且用满全部十六进制数字


def region(source=None, **meta):
    if source is not None:
        meta["source_path"] = str(source)
    return call(XPSRegion, "C1s", [284.0, 285.0, 286.0], [10.0, 20.0, 30.0], meta)


def spectrum_text(scale=1.0):
    return "\n".join(f"{be:.2f},{scale * (100 * np.exp(-((be - 285.0) / 1.1) ** 2) + 5):.2f}"
                     for be in np.arange(280, 290, 0.25))


def recorded(item):
    assert SHA256_KEY in item.meta and BYTES_KEY in item.meta, "应记录来源指纹"
    return item.meta[SHA256_KEY], item.meta[BYTES_KEY]


def rejected(path, field):
    """契约：非法指纹字段必须被 ValueError 拒绝，且消息点名该字段。"""
    try:
        read_workspace(path)
    except ValueError as error:
        assert field in str(error), str(error)
        return
    except Exception as error:  # noqa: BLE001
        assert False, f"应抛 ValueError，实际 {type(error).__name__}: {error}"
    assert False, "未拒绝非法的来源指纹"


# ---------- 纯函数 ----------

def test_file_digest_matches_published_vectors(tmp_path):
    abc, empty = tmp_path / "abc.bin", tmp_path / "empty.bin"
    abc.write_bytes(b"abc")
    empty.write_bytes(b"")
    assert call(file_digest, abc) == (ABC_DIGEST, 3)
    assert call(file_digest, empty) == (EMPTY_DIGEST, 0)


def test_file_digest_counts_bytes_and_follows_content_changes(tmp_path):
    path = tmp_path / "谱.txt"
    path.write_text("谱线abc", encoding="utf-8")
    expected = hashlib.sha256("谱线abc".encode("utf-8")).hexdigest()
    assert call(file_digest, path) == (expected, 9)  # 三个汉字各占 3 字节
    path.write_text("other", encoding="utf-8")
    assert call(file_digest, path) == (hashlib.sha256(b"other").hexdigest(), 5)
    assert call(file_digest, path)[0] != expected


@pytest.mark.parametrize("kind", ["missing", "directory"])
def test_file_digest_reports_unreadable_sources_as_missing(tmp_path, kind):
    assert call(file_digest, tmp_path / "gone.bin" if kind == "missing" else tmp_path) is None


def test_record_digest_reads_each_file_once_and_skips_unbound_regions(tmp_path, monkeypatch):
    a, b, missing = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "gone.csv"
    a.write_text("a", encoding="utf-8")
    b.write_text("bb", encoding="utf-8")
    calls, real = [], provenance.file_digest

    def counting(source):
        calls.append(Path(source))
        return real(source)

    monkeypatch.setattr(provenance, "file_digest", counting)
    first, second, third = region(a), region(a), region(b)
    unbound, lost = region(), region(missing)
    assert call(record_digest, [first, second, third, unbound, lost]) == [str(missing)]
    assert calls == [a, b, missing]
    assert recorded(first) == call(file_digest, a)
    assert recorded(second) == recorded(first)
    assert recorded(third) == call(file_digest, b)
    assert SHA256_KEY not in unbound.meta and BYTES_KEY not in lost.meta


def test_record_digest_keeps_a_digest_that_is_already_recorded(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("a", encoding="utf-8")
    stamped = region(path, **{SHA256_KEY: "f" * 64, BYTES_KEY: 1})
    assert call(record_digest, [stamped]) == []
    assert recorded(stamped) == ("f" * 64, 1)


def test_changed_sources_lists_only_files_rewritten_since_the_digest(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("a", encoding="utf-8")
    b.write_text("b", encoding="utf-8")
    first, second, again = region(a), region(b), region(b)
    assert call(record_digest, [first, second, again]) == []
    saved_a, saved_b = recorded(first)[0], recorded(second)[0]
    assert call(changed_sources, [first, second, again]) == []
    b.write_text("rewritten", encoding="utf-8")
    a.write_text("a", encoding="utf-8")  # 重新保存但内容未变
    assert call(changed_sources, [first, second, again]) == [(str(b), saved_b, call(file_digest, b)[0])]
    a.write_text("changed", encoding="utf-8")
    assert call(changed_sources, [first, second, again]) == [
        (str(a), saved_a, call(file_digest, a)[0]), (str(b), saved_b, call(file_digest, b)[0])]
    b.unlink()
    assert call(changed_sources, [first, second, again]) == [(str(a), saved_a, call(file_digest, a)[0])]
    a.unlink()
    assert call(changed_sources, [first, second, again]) == []


def test_changed_sources_ignores_regions_without_a_digest_or_a_source(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("rewritten", encoding="utf-8")
    assert call(changed_sources, [region(path)]) == []
    assert call(changed_sources, [region(path, **{BYTES_KEY: 3})]) == []
    assert call(changed_sources, [region(None, **{SHA256_KEY: "f" * 64})]) == []


def test_digest_never_enters_the_sample_identity(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("a", encoding="utf-8")
    plain = region(path)
    other = region(path, **{SHA256_KEY: "f" * 64, BYTES_KEY: 2})
    assert call(record_digest, [plain]) == []
    assert recorded(plain)[0] != recorded(other)[0]
    assert call(sample_key, plain) == call(sample_key, other)


# ---------- 导入 ----------

def test_import_records_the_digest_of_each_regions_own_file(tmp_path):
    (tmp_path / "a.csv").write_text(spectrum_text(), encoding="utf-8")
    (tmp_path / "b.csv").write_text(spectrum_text(2.0), encoding="utf-8")
    regions = call(sniff_and_import, tmp_path)
    by_source = {Path(item.meta["source_path"]).name: item for item in regions}
    assert set(by_source) == {"a.csv", "b.csv"}
    for name, item in by_source.items():
        assert recorded(item) == call(file_digest, tmp_path / name)


def test_import_warns_when_a_digest_cannot_be_read(tmp_path, monkeypatch):
    path = tmp_path / "a.csv"
    path.write_text(spectrum_text(), encoding="utf-8")
    monkeypatch.setattr(provenance, "file_digest", lambda source: None)
    regions = call(sniff_and_import, path)
    assert len(regions) == 1 and SHA256_KEY not in regions[0].meta
    assert ("source_digest_unavailable", "warning") in {(i.code, i.severity) for i in regions.issues}


# ---------- 会话 ----------

def saved_workspace(tmp_path, item):
    path = tmp_path / "现场.axp.json"
    call(save_workspace, path, [item], {}, [], call(normalize_state, {}, [item]))
    return path


@pytest.mark.parametrize("size", [0, 1])
def test_workspace_round_trip_preserves_the_digest(tmp_path, size):
    path = tmp_path / "a.csv"
    path.write_text("a", encoding="utf-8")
    item = region(path, **{SHA256_KEY: EVERY_DIGIT, BYTES_KEY: size})
    restored = call(read_workspace, saved_workspace(tmp_path, item))["regions"][0]
    assert recorded(restored) == (EVERY_DIGIT, size)


@pytest.mark.parametrize("field,value", [
    (SHA256_KEY, "abc"), (SHA256_KEY, 7), (SHA256_KEY, ABC_DIGEST.upper()),
    (SHA256_KEY, ABC_DIGEST[:-1]), (BYTES_KEY, -1), (BYTES_KEY, 1.5), (BYTES_KEY, True),
])
def test_workspace_rejects_malformed_digest_fields(tmp_path, field, value):
    source = tmp_path / "a.csv"
    source.write_text("a", encoding="utf-8")
    path = saved_workspace(tmp_path, region(source, **{SHA256_KEY: ABC_DIGEST, BYTES_KEY: 1}))
    document = json.loads(path.read_text(encoding="utf-8"))
    document["regions"][0]["meta"][field] = value
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    rejected(path, field)


# ---------- 界面 ----------

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def dialogs(monkeypatch, save=None, load=None):
    if save is not None:
        monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(save), "")))
    if load is not None:
        monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(load), "")))


def status(win):
    return win.statusBar().currentMessage()


def test_opening_a_workspace_reports_sources_rewritten_since_it_was_saved(qapp, tmp_path, monkeypatch):
    from autoxps.gui.main_window import MainWindow

    source = tmp_path / "Cu2p.csv"
    source.write_text(spectrum_text(), encoding="utf-8")
    win = call(MainWindow)
    try:
        call(win.load_file, source)
        assert len(win._regions) == 1, "导入应生成一条谱"
        saved_digest = recorded(win._regions[0])[0]
        assert saved_digest == call(file_digest, source)[0]
        target = tmp_path / "现场.axp.json"
        dialogs(monkeypatch, save=target)
        call(win._on_save_session)
        assert target.exists(), "会话应已保存"
        source.write_text(spectrum_text(3.0), encoding="utf-8")
        dialogs(monkeypatch, load=target)
        call(win._on_open_session)
        assert "1 个源文件在保存后被改写" in status(win)
        log = win._log.toPlainText()
        assert f"[来源变化] {source}" in log and saved_digest in log and call(file_digest, source)[0] in log
        assert recorded(win._regions[0])[0] == saved_digest  # 会话内的记录不被当前文件覆盖
    finally:
        win.close()


def test_unchanged_or_missing_sources_open_without_a_notice(qapp, tmp_path, monkeypatch):
    from autoxps.gui.main_window import MainWindow

    source = tmp_path / "Cu2p.csv"
    source.write_text(spectrum_text(), encoding="utf-8")
    win = call(MainWindow)
    try:
        call(win.load_file, source)
        assert len(win._regions) == 1, "导入应生成一条谱"
        target = tmp_path / "现场.axp.json"
        dialogs(monkeypatch, save=target, load=target)
        call(win._on_save_session)
        assert target.exists(), "会话应已保存"
        source.write_text(spectrum_text(), encoding="utf-8")  # 重新保存，内容相同
        call(win._on_open_session)
        assert "被改写" not in status(win) and "[来源变化]" not in win._log.toPlainText()
        source.unlink()
        call(win._on_open_session)
        assert "被改写" not in status(win) and "[来源变化]" not in win._log.toPlainText()
        assert len(win._regions) == 1 and recorded(win._regions[0])[1] > 0
    finally:
        win.close()


def test_old_workspace_without_digests_is_not_backfilled(qapp, tmp_path, monkeypatch):
    from autoxps.gui.main_window import MainWindow

    source = tmp_path / "Cu2p.csv"
    source.write_text(spectrum_text(), encoding="utf-8")
    win = call(MainWindow)
    try:
        call(win.load_file, source)
        assert len(win._regions) == 1, "导入应生成一条谱"
        recorded(win._regions[0])
        target = tmp_path / "现场.axp.json"
        dialogs(monkeypatch, save=target, load=target)
        call(win._on_save_session)
        assert target.exists(), "会话应已保存"
        document = json.loads(target.read_text(encoding="utf-8"))
        for field in (SHA256_KEY, BYTES_KEY):
            document["regions"][0]["meta"].pop(field)
        target.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
        source.write_text(spectrum_text(3.0), encoding="utf-8")
        call(win._on_open_session)
        assert len(win._regions) == 1, "旧会话应正常恢复"
        assert SHA256_KEY not in win._regions[0].meta and BYTES_KEY not in win._regions[0].meta
        assert "被改写" not in status(win) and "[来源变化]" not in win._log.toPlainText()
    finally:
        win.close()


# ---------- 报告 ----------

@pytest.mark.parametrize("integrated", [False, True])
def test_diagnostics_sheet_puts_the_digest_next_to_each_source(tmp_path, integrated):
    source = tmp_path / "a.csv"
    source.write_text("a", encoding="utf-8")
    stamped, plain = region(source), region(source)
    plain.name = "O1s"
    call(record_digest, [stamped])
    if integrated:
        results = [(item, {"phases": ["Cu metal"], "fractions": [1.0], "std": [0.0], "refined": None})
                   for item in (stamped, plain)]
        path = call(export_integrated_report, tmp_path / "all.xlsx", results)
    else:
        path = call(export_report, tmp_path / "single.xlsx", stamped, None, None)
    book = openpyxl.load_workbook(path)
    try:
        rows = list(book["诊断"].values)
        assert rows[0][6:] == ("数据源", "源文件 SHA-256", "源文件字节数", "数据工作表")
        by_region = {row[0]: row[6:9] for row in rows[1:]}
        assert by_region["C1s"] == (str(source), *call(file_digest, source))
        if integrated:
            assert by_region["O1s"] == (str(source), "未记录", "未记录")
        else:
            assert list(by_region) == ["C1s"]
    finally:
        book.close()


@pytest.mark.parametrize("stamped", [True, False])
def test_report_writes_the_digest_or_says_it_was_not_recorded(tmp_path, stamped):
    source = tmp_path / "a.csv"
    source.write_text("a", encoding="utf-8")
    item = region(source)
    if stamped:
        call(record_digest, [item])
    book = openpyxl.load_workbook(call(export_report, tmp_path / "single.xlsx", item, None, None))
    try:
        sheet = book["Summary"]
        rows = list(sheet.values)
        labels = [row[0] for row in rows]
        assert labels.count("源文件 SHA-256") == 1 and labels.count("源文件字节数") == 1
        require("能量校准 (eV)" in labels, "汇总页应有“能量校准 (eV)”一行")
        assert labels.index("能量校准 (eV)") + 1 == labels.index("源文件 SHA-256")
        assert labels.index("源文件 SHA-256") + 1 == labels.index("源文件字节数")
        by_label = {row[0]: row[1] for row in rows if row[0]}
        if stamped:
            assert by_label["源文件 SHA-256"] == call(file_digest, source)[0]
            assert by_label["源文件字节数"] == 1
        else:
            assert by_label["源文件 SHA-256"] == "未记录"
            assert by_label["源文件字节数"] == "未记录"
        note_row = labels.index("源文件字节数") + 1  # 0 基行号：不确定度说明紧随其后
        note = rows[note_row][0]
        require(isinstance(note, str), "不确定度说明应在汇总页首列，紧随源文件字节数之后")
        assert note.startswith("CNN采样标准差反映 MC-Dropout 采样波动")
        assert rows[note_row][1] is None and rows[note_row][2] is None  # 合并单元格只在首列
        # 说明只合并自己这一行的前三列：不向右延伸到没有设宽度的列，也不把下面一行并进来
        assert [str(span) for span in sheet.merged_cells.ranges
                if f"A{note_row + 1}" in span] == [f"A{note_row + 1}:C{note_row + 1}"]
        assert sheet.row_dimensions[note_row + 1].height == 90
        # xlsxwriter 写出的列宽带约 0.71 字符的内边距；只给前三列各设一个宽度
        assert sorted((column.min, column.max) for column in sheet.column_dimensions.values()) == [
            (1, 1), (2, 2), (3, 3)]
        assert [sheet.column_dimensions[name].width for name in "ABC"] == pytest.approx([35, 36, 20], abs=0.9)
        chain_row = note_row + 1  # 0 基行号：变换链紧随不确定度说明；没有记录时如实说明
        assert rows[chain_row][:2] == ("变换链", "未记录变换链；重新分析可生成。")
        assert sheet.row_dimensions[chain_row + 1].height == 120
        assert len(sheet._images) == 1, "汇总页应有一张谱图"
        assert sheet._images[0].anchor._from.row == chain_row + 2  # 变换链后空一行放谱图
        assert sheet._images[0].anchor._from.col == 0  # 谱图从首列放起
    finally:
        book.close()
