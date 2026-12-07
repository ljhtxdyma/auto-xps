"""两列文本导入器测试。"""
from operator import getitem

import numpy as np
import pytest

from autoxps.core.context import sample_key
from autoxps.core.importers import sniff_and_import
from autoxps.core.importers.text import read_two_column
from contracts import call, raises


def test_read_simple_csv(tmp_path):
    f = tmp_path / "s.csv"
    f.write_text("780.0,100\n780.1,200\n780.2,150\n", encoding="utf-8")
    regions = call(read_two_column, f)
    assert len(regions) == 1
    r = regions[0]
    assert r.name == "s"
    assert list(r.be) == pytest.approx([780.0, 780.1, 780.2])
    assert list(r.counts) == pytest.approx([100.0, 200.0, 150.0])


def test_read_with_label_header_and_bom(tmp_path):
    f = tmp_path /("带标签.csv")
    f.write_bytes(
        "\ufeffCo2p CoO\r\n840.0\t1.0\r\n839.9\t1.5\r\n839.8\t2.0\r\n".encode("utf-8")
    )
    regions = call(read_two_column, f)
    assert len(regions) == 1
    assert regions[0].name == "Co2p CoO"  # 标签行作为名称
    assert list(regions[0].be) == pytest.approx([839.8, 839.9, 840.0])  # 降序转升序


def test_read_descending_be(tmp_path):
    f = tmp_path / "d.txt"
    f.write_text("5.0 1\n4.0 2\n3.0 3\n", encoding="utf-8")
    regions = call(read_two_column, f)
    assert list(regions[0].be) == pytest.approx([3.0, 4.0, 5.0])
    assert list(regions[0].counts) == pytest.approx([3.0, 2.0, 1.0])


def test_reject_junk_file(tmp_path):
    f = tmp_path / "bad.csv"
    f.write_text("hello world\nfoo bar baz\n", encoding="utf-8")
    raises(ValueError, read_two_column, f, match="数值")


def test_sniff_dispatch_by_extension(tmp_path):
    f = tmp_path / "s.csv"
    f.write_text("1.0,10\n1.1,20\n", encoding="utf-8")
    regions = call(sniff_and_import, f)
    assert len(regions) == 1


def test_sniff_unknown_extension(tmp_path):
    f = tmp_path / "s.xyz"
    f.write_text("1.0,10\n", encoding="utf-8")
    raises(ValueError, sniff_and_import, f, match="格式")


def test_kfitting_garbage_bytes_friendly_error(tmp_path):
    """非文本/非 json 垃圾字节 → 中文 ValueError（不裸抛 UnicodeDecodeError）。"""
    from autoxps.core.importers.kfitting import read_kfitting

    f = tmp_path / "garbage.json"
    f.write_bytes(b"\x00\xff\xfe not text")
    raises(ValueError, read_kfitting, f, match="不是有效的 json")


def _export(path, header, count="1", rows="284.5,1000\n284.4,1100\n284.3,1050\n"):
    """MultiPak 的 ASCII 谱导出：文字文件头、列数行，然后是“结合能,强度”数据行。"""
    path.write_text("".join(f"{line}\n" for line in header) + f"{count}\n" + rows, encoding="utf-8")
    return path


@pytest.mark.parametrize(("header", "count", "label", "expected"), [
    (["Sample A", "as received", "C1s"], "1", "C1s", ["Sample A", "as received"]),
    (["Sample A,", "as received,", "C1s,"], "1,", "C1s", ["Sample A", "as received"]),
    (["Sample A,", "as received,", ",", "Sample A,", "as received,", "C1s,"], "1,", "C1s",
     ["Sample A", "as received", "Sample A", "as received"]),
    (["Sample A", "", "C1s"], "1", "C1s", ["Sample A"]),
    (["Sample A", "20210501", "C1s"], "1", "C1s", ["Sample A", "20210501"]),
    # 注释恰好是整数、区域标签是两个词：注释之后跟的是文字，不是数据行，所以它不是列数行。
    (["Sample A", "1", "C 1s"], "1", "C 1s", ["Sample A", "1"]),
    (["# exported by the instrument software", "Sample A", "C1s"], "1", "C1s", ["Sample A"]),
], ids=["plain", "trailing-commas", "doubled-header", "empty-comment", "integer-comment",
        "integer-comment-then-two-word-label", "comment-line"])
def test_multipak_ascii_export_is_read_with_its_region_label(tmp_path, header, count, label, expected):
    region = call(read_two_column, _export(tmp_path / "sample_C.csv", header, count))[0]
    assert region.name == label
    assert list(region.be) == pytest.approx([284.3, 284.4, 284.5])
    assert list(region.counts) == pytest.approx([1050, 1100, 1000])
    assert call(getitem, region.meta, "export_header") == expected
    assert [warning for warning in call(getitem, region.meta, "import_warnings") if "不含采集参数" in warning]


def test_multipak_ascii_export_with_several_intensities_is_rejected_with_its_count(tmp_path):
    path = _export(tmp_path / "two.csv", ["Sample A", "C1s"], count="2",
                   rows="284.5,1000,900\n284.4,1100,950\n284.3,1050,920\n")
    raises(ValueError, read_two_column, path, match="第 3 行声明了 2 列强度")


def test_multipak_ascii_export_rejects_text_after_the_data(tmp_path):
    path = _export(tmp_path / "mixed.csv", ["Sample A", "C1s"], rows="284.5,1000\nnext block\n284.3,1050\n")
    raises(ValueError, read_two_column, path, match="第 5 行必须恰好包含两列数值")


def test_multipak_ascii_export_skips_blank_and_comment_lines_after_the_count_line(tmp_path):
    path = _export(tmp_path / "gaps.csv", ["Sample A", "C1s"],
                   rows="284.5,1000\n\n# acquired twice\n284.4,1100\n284.3,1050\n")
    region = call(read_two_column, path)[0]
    assert region.name == "C1s"
    assert list(region.be) == pytest.approx([284.3, 284.4, 284.5])
    assert list(region.counts) == pytest.approx([1050, 1100, 1000])


@pytest.mark.parametrize("header", [["Kinetic Energy (eV),Counts", "Sample A", "C1s"],
                                    ["Sample A", "Kinetic Energy (eV),Counts"]])
def test_multipak_ascii_export_cannot_declare_a_kinetic_axis(tmp_path, header):
    path = _export(tmp_path / "kinetic.csv", header)
    raises(ValueError, read_two_column, path, match="结合能 eV")


def test_count_line_without_a_region_label_keeps_the_plain_text_error(tmp_path):
    path = tmp_path / "bare.csv"
    path.write_text("1\n2 20\n3 30\n", encoding="utf-8")
    raises(ValueError, read_two_column, path, match="第 1 行")


@pytest.mark.parametrize("content", ["780.0,100\n780.1,200\n780.2,150\n",
                                     "Co2p CoO\n840.0\t1.0\n839.9\t1.5\n839.8\t2.0\n"])
def test_plain_two_column_text_gets_no_export_warning(tmp_path, content):
    path = tmp_path / "plain.txt"
    path.write_text(content, encoding="utf-8")
    assert "import_warnings" not in call(read_two_column, path)[0].meta


def test_multipak_ascii_exports_stay_separate_samples_and_report_the_missing_parameters(tmp_path):
    """文件头里的样品名不可靠（不同样品可能同名）：每个导出文件仍是一个样本。"""
    for name in ("C1s", "O1s"):
        _export(tmp_path / f"sample_{name}.csv", ["Sample A", "as received", name])
    result = call(sniff_and_import, tmp_path)
    assert len(result) == 2
    assert len({sample_key(region) for region in result}) == 2
    warnings = [issue for issue in result.issues if issue.code == "import_warning"]
    assert len(warnings) == 2
    assert all("不含采集参数" in issue.message for issue in warnings)
    assert result.summary().endswith("提示 2")
