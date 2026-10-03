"""两列文本导入器测试。"""
import numpy as np
import pytest

from autoxps.core.importers import sniff_and_import
from autoxps.core.importers.text import read_two_column


def test_read_simple_csv(tmp_path):
    f = tmp_path / "s.csv"
    f.write_text("780.0,100\n780.1,200\n780.2,150\n", encoding="utf-8")
    regions = read_two_column(f)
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
    regions = read_two_column(f)
    assert len(regions) == 1
    assert regions[0].name == "Co2p CoO"  # 标签行作为名称
    assert list(regions[0].be) == pytest.approx([839.8, 839.9, 840.0])  # 降序转升序


def test_read_descending_be(tmp_path):
    f = tmp_path / "d.txt"
    f.write_text("5.0 1\n4.0 2\n3.0 3\n", encoding="utf-8")
    regions = read_two_column(f)
    assert list(regions[0].be) == pytest.approx([3.0, 4.0, 5.0])
    assert list(regions[0].counts) == pytest.approx([3.0, 2.0, 1.0])


def test_reject_junk_file(tmp_path):
    f = tmp_path / "bad.csv"
    f.write_text("hello world\nfoo bar baz\n", encoding="utf-8")
    with pytest.raises(ValueError, match="数值"):
        read_two_column(f)


def test_sniff_dispatch_by_extension(tmp_path):
    f = tmp_path / "s.csv"
    f.write_text("1.0,10\n1.1,20\n", encoding="utf-8")
    regions = sniff_and_import(f)
    assert len(regions) == 1


def test_sniff_unknown_extension(tmp_path):
    f = tmp_path / "s.xyz"
    f.write_text("1.0,10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="格式"):
        sniff_and_import(f)


def test_kfitting_garbage_bytes_friendly_error(tmp_path):
    """非文本/非 json 垃圾字节 → 中文 ValueError（不裸抛 UnicodeDecodeError）。"""
    from autoxps.core.importers.kfitting import read_kfitting

    f = tmp_path / "garbage.json"
    f.write_bytes(b"\x00\xff\xfe not text")
    with pytest.raises(ValueError, match="不是有效的 json"):
        read_kfitting(f)
