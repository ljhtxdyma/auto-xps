"""Real, asymmetric DSET array oracle plus strict native-boundary tests."""
from pathlib import Path
import hashlib
import json
import struct

from operator import getitem

import numpy as np
import pytest

from autoxps.core.context import orbital_name, sample_key
from autoxps.core.importers import sniff_and_import
from autoxps.core.importers.kratos_dset import _source, read_dset
from autoxps.core.importers.kratos_dset_binary import Cursor, _field, parse_dset
from autoxps.core.importers.kratos_dset_schema import FIELDS
from autoxps.core.session import read_workspace, save_workspace
from contracts import call, raises

DATA = Path(__file__).parent / "data" / "kratos_dset"
SOURCE = DATA / "KratosDSET.dset"
MANIFEST = json.loads((DATA / "manifest.json").read_text())
ORACLE = json.loads((DATA / "oracle.json").read_text())


def location(identifier, object_id=2):
    return MANIFEST["objects"][object_id - 1]["field_offsets"][str(identifier)]


def changed(tmp_path, changes=(), *, raw=None):
    data = bytearray(SOURCE.read_bytes() if raw is None else raw)
    for offset, fmt, value in changes:
        struct.pack_into(fmt, data, offset, value)
    path = tmp_path / "真实测量.DSET"
    path.write_bytes(data)
    return path


def replace_text(data, identifier, value, object_id=2):
    offset = location(identifier, object_id)
    length = struct.unpack_from(">I", data, offset + 4)[0]
    assert len(value) <= length
    data[offset+8:offset+8+4*length] = value.ljust(length, "\0").encode("utf-32-be")


def remove_bytes(data, start, length, object_id=2):
    """Independent fixture edit preserving all absolute offsets and block lengths."""
    data = bytearray(data)
    base = MANIFEST["objects"][object_id - 1]["offset"]
    old_length = struct.unpack_from(">I", data, base)[0]
    struct.pack_into(">I", data, base, old_length - length)
    del data[start:start+length]
    for index in range(object_id, 4):
        entry = 1040 + 28 * index + 20
        offset = struct.unpack_from(">I", data, entry)[0] - length
        struct.pack_into(">II", data, entry, offset, offset)
    return data


def test_real_fixture_provenance_and_all_asymmetric_points():
    for entry in MANIFEST["files"]:
        raw = (DATA / entry["path"]).read_bytes()
        assert len(raw) == entry["bytes"]
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
    regions = call(sniff_and_import, SOURCE)
    assert len(regions) == 3
    for region, expected in zip(regions, ORACLE):
        assert region.name == expected["name"]
        np.testing.assert_array_equal(region.counts, expected["expected_counts"])
        np.testing.assert_allclose(region.be, expected["expected_be"], rtol=0, atol=2e-12)
        assert expected["source_counts"] != expected["expected_counts"]
        assert call(getitem, region.meta, "hv") == 1486.69
        assert region.meta["counts_unit"] == "counts"


def test_metadata_keeps_counts_tf_auxiliary_and_conservative_identity():
    regions = call(read_dset, SOURCE)
    assert [call(getitem, r.meta, "scans") for r in regions] == [1, 1, 25]
    assert all(call(getitem, r.meta, "dwell_time") == .1 for r in regions)
    assert len({call(sample_key, r) for r in regions}) == 3
    assert [call(orbital_name, r) for r in regions] == ["scratch", "Si2p", "C1s"]
    assert "N1s" in regions[0].meta["import_warning"]
    auxiliary = call(getitem, regions[0].meta, "kratos_auxiliary_objects")

    def auxiliary_value(key):
        return call(getitem, call(getitem, call(getitem, call(getitem, auxiliary, 0), "fields"), key), "value")

    assert auxiliary_value("3279") == 900
    assert auxiliary_value("3013") == list(range(7, 122))
    definitions = [(1476.69, 0.1, 101), (1380.69, 0.025, 281), (1191.69, 0.025, 561)]
    for region, definition in zip(regions, definitions, strict=True):
        meta = region.meta
        assert meta["source_path"] == str(SOURCE.resolve())
        assert "major2" in meta["reader"] and meta["identity_warning"]
        assert meta["source_axis"] == "kinetic"
        assert call(getitem, meta, "source_energy_unit") == "eV"
        assert call(getitem, meta, "dwell_time_s") == .1
        assert call(getitem, meta, "source_axis_definition") == dict(zip(("start", "step", "points"), definition))
        transmission = call(getitem, meta, "transmission_function")
        assert transmission["applied"] is False
        assert len(call(getitem, transmission, "values")) == 24
        work_function = call(getitem, call(getitem, call(getitem, meta, "kratos_object"), "fields"), "3112")
        assert call(getitem, work_function, "value") == -4.33


def test_roundtrip_preserves_exact_arrays_fields_and_identity(tmp_path):
    regions = call(read_dset, SOURCE)
    path = call(save_workspace, tmp_path / "snapshot.axp.json", regions, {}, [str(SOURCE)], {})
    restored = call(getitem, call(read_workspace, path), "regions")
    for before, after in zip(regions, restored):
        np.testing.assert_array_equal(before.be, after.be)
        np.testing.assert_array_equal(before.counts, after.counts)
        assert before.meta == after.meta
        assert call(sample_key, before) == call(sample_key, after)


def test_same_names_and_different_paths_never_merge(tmp_path):
    data = bytearray(SOURCE.read_bytes())
    replace_text(data, 37, "C 1s", 3)
    regions = call(read_dset, changed(tmp_path, raw=data))
    assert [r.name for r in regions] == ["scratch", "C 1s", "C 1s"]
    assert len({call(sample_key, r) for r in regions}) == 3
    assert call(sample_key, regions[2]) != call(sample_key, call(getitem, call(read_dset, SOURCE), 2))


@pytest.mark.parametrize("label,step,expected", [
    ("Binding Energy", .1, 1476.69), ("Binding Energy", -.1, 1466.69),
    ("Kinetic Energy", .1, 0.0), ("Kinetic Energy", -.1, 10.0),
])
def test_axis_labels_and_both_directions_preserve_pairs(tmp_path, label, step, expected):
    data = bytearray(SOURCE.read_bytes())
    replace_text(data, 5, label)
    region = call(getitem, call(read_dset, changed(tmp_path, [(location(4)+4, ">d", step)], raw=data)), 0)
    assert region.be[0] == pytest.approx(expected)
    source = ORACLE[0]["source_counts"]
    ascending = (label == "Binding Energy") == (step > 0)
    np.testing.assert_array_equal(region.counts, source if ascending else source[::-1])


def test_explicit_mg_reference_is_used_without_al_fallback(tmp_path):
    region = call(getitem, call(read_dset, changed(tmp_path, [(location(3080)+4, ">i", 0)])), 0)
    assert call(getitem, region.meta, "hv") == 1253.6
    np.testing.assert_allclose(region.be, np.asarray(ORACLE[0]["expected_be"]) + 1253.6 - 1486.69)


def test_be_does_not_require_source_and_cps_are_unchanged(tmp_path):
    data = bytearray(SOURCE.read_bytes())
    replace_text(data, 5, "Binding Energy")
    replace_text(data, 9, "CPS")
    data = remove_bytes(data, location(3080), 8)
    region = call(getitem, call(read_dset, changed(tmp_path, raw=data)), 0)
    assert "hv" not in region.meta
    assert region.meta["intensity_unit"] == "CPS"
    np.testing.assert_array_equal(region.counts, ORACLE[0]["source_counts"])


@pytest.mark.parametrize("identifier", [3, 3080])
def test_missing_axis_or_source_rejected(tmp_path, identifier):
    length = 12 if identifier == 3 else 8
    data = remove_bytes(SOURCE.read_bytes(), location(identifier), length)
    raises(ValueError, read_dset, changed(tmp_path, raw=data), match="缺少")


@pytest.mark.parametrize("identifier,value,message", [
    (1, 2, "XPS"), (2, 4, "XPS"), (99, 0, "扫描"),
    (3011, 101, "点数"), (3080, 100, "枚举"), (3080, 2, "光源"),
])
def test_invalid_scalar_definitions(tmp_path, identifier, value, message):
    raises(ValueError, read_dset, changed(tmp_path, [(location(identifier)+4, ">i", value)]), match=message)


@pytest.mark.parametrize("identifier,value", [(4, 0), (7, 0), (7, -1), (3, float("nan")),
                                                (4, float("inf")), (7, float("-inf"))])
def test_invalid_float_definitions(tmp_path, identifier, value):
    raises(ValueError, read_dset, changed(tmp_path, [(location(identifier)+4, ">d", value)]))


@pytest.mark.parametrize("identifier,value,message", [
    (5, "Energy", "能量轴"), (6, "keV", "单位"), (8, "Other", "标签"),
    (9, "amps", "单位"), (37, "", "名称"),
])
def test_explicit_labels_are_required(tmp_path, identifier, value, message):
    data = bytearray(SOURCE.read_bytes())
    replace_text(data, identifier, value)
    raises(ValueError, read_dset, changed(tmp_path, raw=data), match=message)


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_invalid_counts(tmp_path, value):
    raises(ValueError, read_dset, changed(tmp_path, [(location(12)+8, ">f", value)]))


@pytest.mark.parametrize("size", [0, 1, 23, 1024, 1040, 2000, 2832, 2846, 12683])
def test_truncated_files(tmp_path, size):
    raises(ValueError, read_dset, changed(tmp_path, raw=SOURCE.read_bytes()[:size]))


@pytest.mark.parametrize("offset,value,message", [
    (0, 0, "magic"), (4, 3, "版本"), (12, 1000, "布局"), (16, 1040, "布局"),
    (20, 0, "布局"), (20, 65, "布局"), (1024, 9, "动态"), (1036, 1036, "链接"),
    (1040+28*4, 1, "目录尾"), (1040+20, 3000, "分裂"),
    (2832, 0, "长度"), (2832, 1000000, "长度"), (2832, 557, "长度"),
    (2836, 2, "编号"), (2840, 1, "头标记"),
])
def test_invalid_header_directory_and_object_bounds(tmp_path, offset, value, message):
    raises(ValueError, read_dset, changed(tmp_path, [(offset, ">I", value)]), match=message)


def test_overlapping_object_and_unexpected_tail(tmp_path):
    for data in [SOURCE.read_bytes()+b"tail", bytearray(SOURCE.read_bytes())]:
        if isinstance(data, bytearray):
            struct.pack_into(">II", data, 1040+28+20, 2832, 2832)
        raises(ValueError, read_dset, changed(tmp_path, raw=data), match="尾|重叠")


@pytest.mark.parametrize("identifier,value,message", [(3, 999999, "未知字段"),
    (3, 4, "重复字段"), (3, 5615, "层级"), (12, 5616, "层级"), (12, 5587, "传输函数")])
def test_unknown_duplicate_and_wrong_scope_fields(tmp_path, identifier, value, message):
    raises(ValueError, read_dset, changed(tmp_path, [(location(identifier), ">I", value)]), match=message)


def test_field_reader_refuses_the_nested_object_type_by_itself():
    """对象遍历把 5587（嵌套对象）直接交给传输函数分支，文件层面走不到字段读取器里的这条规则；
    读取器自己拿到它时必须拒绝，不能把类型码 0 当数据格式去读。"""
    raises(ValueError, _field, Cursor(struct.pack(">II", 5587, 12), 4, 8), {}, 5587, "root", match="嵌套对象")


@pytest.mark.parametrize("identifier", [5, 12, 3013, 5615])
def test_oversized_string_or_numeric_arrays(tmp_path, identifier):
    raises(ValueError, read_dset, changed(tmp_path, [(location(identifier)+4, ">I", 0xFFFFFFFF)]), match="越界")


def test_bad_string_encoding_and_invalid_cursor_size(tmp_path):
    raises(ValueError, read_dset, changed(tmp_path, [(location(5)+8, ">I", 0x110000)]), match="编码")
    raises(ValueError, call(Cursor, b"abcd", 0, 4).take, -1, match="越界")


@pytest.mark.parametrize("offset,value", [
    (5216, 1), (5228, 5616), (5628, 1), (5632, 1), (3388, 1), (3392, 1),
])
def test_invalid_tree_markers_and_tf_order(tmp_path, offset, value):
    raises(ValueError, read_dset, changed(tmp_path, [(offset, ">I", value)]))


def test_missing_end_marker_and_additional_tf_data(tmp_path):
    data = remove_bytes(SOURCE.read_bytes(), 3388, 8, 1)
    raises(ValueError, read_dset, changed(tmp_path, raw=data), match="结束标记")
    data = bytearray(SOURCE.read_bytes())
    struct.pack_into(">I", data, 3396, 2248)
    raises(ValueError, read_dset, changed(tmp_path, raw=data), match="额外层级")


@pytest.mark.parametrize("identifier,index,value", [(5615, 1, 0), (5616, 0, 0),
    (5616, 0, -1), (5616, 0, float("nan"))])
def test_transmission_validation(tmp_path, identifier, index, value):
    raises(ValueError, read_dset, changed(tmp_path, [(location(identifier)+8+8*index, ">d", value)]))


def test_short_tf_and_missing_tf_are_handled(tmp_path):
    data = bytearray(SOURCE.read_bytes())
    struct.pack_into(">I", data, location(5616)+4, 23)
    data = remove_bytes(data, location(5616)+8+23*8, 8)
    raises(ValueError, read_dset, changed(tmp_path, raw=data), match="点数")
    start, end = location(5587), MANIFEST["objects"][1]["end"]
    data = remove_bytes(SOURCE.read_bytes(), start, end-start-8)
    region = call(getitem, call(read_dset, changed(tmp_path, raw=data)), 0)
    assert "transmission_function" not in region.meta


def test_flags_and_auxiliary_semantics_are_checked(tmp_path):
    raises(ValueError, read_dset, changed(tmp_path, [(1040+28, ">H", 8)]), match="采集标志")
    raises(ValueError, read_dset, changed(tmp_path, [(location(38, 1)+4, ">i", 0)]), match="Time Delay")


def test_empty_spectrum_file_rejected(tmp_path):
    data = bytearray(SOURCE.read_bytes()[:3396])
    struct.pack_into(">I", data, 20, 1)
    data[1040+28:2832] = bytes(2832-1040-28)
    raises(ValueError, read_dset, changed(tmp_path, raw=data), match="没有")


def test_block_with_only_its_end_marker_is_the_shortest_valid_object():
    """对象块长度的下限 20 是 16 字节块头加 8 字节结束标记：只剩结束标记的对象合法，没有字段。"""
    base, end = MANIFEST["objects"][0]["offset"], MANIFEST["objects"][0]["end"]
    data = remove_bytes(SOURCE.read_bytes(), base + 16, end - base - 16 - 8, 1)
    assert struct.unpack_from(">I", data, base)[0] == 20
    objects = call(getitem, call(parse_dset, data), 1)
    assert call(getitem, objects, 0).fields == {}


def test_raw_decoder_preserves_known_field_scope():
    packed = call(parse_dset, SOURCE.read_bytes())
    header, objects = call(getitem, packed, 0), call(getitem, packed, 1)
    assert header["major"] == 2
    assert objects[1].fields[5615]["scope"] == "transmission"
    assert objects[1].fields[12]["scope"] == "root"


def field_size(identifier, object_id=2):
    """一个字段在文件里占的字节数：下一个字段的偏移减去它的偏移（必要字段都没有子字段）。"""
    offsets = MANIFEST["objects"][object_id - 1]["field_offsets"].values()
    start = location(identifier, object_id)
    return min(offset for offset in offsets if offset > start) - start


def test_empty_field_is_a_valid_zero_length_read():
    assert call(call(Cursor, b"abcd", 0, 4).take, 0) == b""


@pytest.mark.parametrize("identifier", [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 37, 99, 3011])
def test_every_required_field_is_demanded_by_name(tmp_path, identifier):
    """13 个必要字段各缺一个时都报“缺少必要字段”，信息里写明缺的是哪一个。"""
    data = remove_bytes(SOURCE.read_bytes(), location(identifier), field_size(identifier))
    raises(ValueError, read_dset, changed(tmp_path, raw=data), match=f"缺少必要字段: \\[{identifier}\\]")


def test_two_point_spectrum_is_a_valid_spectrum(tmp_path):
    """两点谱合法：强度点数不少于 2，且比声明的步数多 1。"""
    data = bytearray(SOURCE.read_bytes())
    struct.pack_into(">i", data, location(3011) + 4, 1)
    struct.pack_into(">I", data, location(12) + 4, 2)
    points = len(ORACLE[0]["source_counts"])
    data = remove_bytes(data, location(12) + 8 + 2 * 4, (points - 2) * 4)
    region = call(getitem, call(read_dset, changed(tmp_path, raw=data)), 0)
    assert region.n_points == 2
    np.testing.assert_array_equal(region.counts, np.asarray(ORACLE[0]["source_counts"])[:2][::-1])


def test_unit_step_is_a_valid_step_and_a_zero_step_is_named(tmp_path):
    """步长 1.0 eV 的结合能谱合法；步长为 0 报“步长、驻留时间或扫描次数无效”。"""
    data = bytearray(SOURCE.read_bytes())
    replace_text(data, 5, "Binding Energy")
    region = call(getitem, call(read_dset, changed(tmp_path, [(location(4) + 4, ">d", 1.0)], raw=data)), 0)
    np.testing.assert_allclose(np.diff(region.be), 1.0)
    raises(ValueError, read_dset, changed(tmp_path, [(location(4) + 4, ">d", 0.0)]),
           match="步长、驻留时间或扫描次数无效")


def test_unsupported_axis_label_is_named_in_the_error(tmp_path):
    data = bytearray(SOURCE.read_bytes())
    replace_text(data, 5, "Energy")
    raises(ValueError, read_dset, changed(tmp_path, raw=data), match="能量轴标签: 'Energy'")


def test_transmission_function_with_two_points_or_unit_spacing_is_valid(tmp_path):
    """两点的传输函数合法；能量间隔为 1 eV 的传输函数合法（轴只要求严格递增）。"""
    data = bytearray(SOURCE.read_bytes())
    for identifier in (5616, 5615):  # 先缩短靠后的块，靠前字段的偏移才不变
        struct.pack_into(">I", data, location(identifier) + 4, 2)
        data = remove_bytes(data, location(identifier) + 8 + 2 * 8, 22 * 8)
    region = call(getitem, call(read_dset, changed(tmp_path, raw=data)), 0)
    assert len(call(getitem, call(getitem, region.meta, "transmission_function"), "values")) == 2
    data = bytearray(SOURCE.read_bytes())
    for index in range(24):
        struct.pack_into(">d", data, location(5615) + 8 + 8 * index, 200.0 + index)
    region = call(getitem, call(read_dset, changed(tmp_path, raw=data)), 0)
    energies = call(getitem, call(getitem, region.meta, "transmission_function"), "kinetic_energy_eV")
    assert energies == [200.0 + index for index in range(24)]


def test_decoded_field_offsets_and_types_match_the_independent_manifest():
    """每个字段记下的偏移等于独立清单里的偏移（字段编号所在的位置），类型等于 schema 里的类型码；
   文件头 24 字节之后到目录边界是注释区。"""
    packed = call(parse_dset, SOURCE.read_bytes())
    header, objects = call(getitem, packed, 0), call(getitem, packed, 1)
    for record in MANIFEST["objects"]:
        fields = call(getitem, objects, record["id"] - 1).fields
        for identifier, offset in record["field_offsets"].items():
            field = call(getitem, fields, int(identifier))
            assert call(getitem, field, "offset") == offset
            assert call(getitem, field, "type") == (0 if int(identifier) == 5587 else FIELDS[int(identifier)][0])
    assert header["comment_bytes_hex"] == SOURCE.read_bytes()[24:1024].hex()


@pytest.mark.parametrize("code,name,energy", [
    (0, "Mg", 1253.6), (1, "Al", 1486.61), (2, "K.E.", None), (3, "Ag", 2984.2), (4, "He I", 21.21),
    (5, "He II", 40.8), (6, "Zr", 2042.4), (7, "Ti", 4510.0), (8, "Al (Mono)", 1486.69),
])
def test_every_energy_reference_code_resolves_to_its_documented_source(code, name, energy):
    """光源参考枚举的九个代码各自对应表里的光源与能量；“K.E.”（0）表示没有可用的光源能量。"""
    assert call(_source, {3080: code}) == (name, energy)
    assert call(_source, {}) == ("unspecified", None)
    raises(ValueError, _source, {3080: 9}, match="枚举")
