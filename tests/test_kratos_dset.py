"""Real, asymmetric DSET array oracle plus strict native-boundary tests."""
from pathlib import Path
import hashlib
import json
import struct

import numpy as np
import pytest

from autoxps.core.context import orbital_name, sample_key
from autoxps.core.importers import sniff_and_import
from autoxps.core.importers.kratos_dset import read_dset
from autoxps.core.importers.kratos_dset_binary import Cursor, parse_dset
from autoxps.core.session import read_workspace, save_workspace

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
    regions = sniff_and_import(SOURCE)
    assert len(regions) == 3
    for region, expected in zip(regions, ORACLE):
        assert region.name == expected["name"]
        np.testing.assert_array_equal(region.counts, expected["expected_counts"])
        np.testing.assert_allclose(region.be, expected["expected_be"], rtol=0, atol=2e-12)
        assert expected["source_counts"] != expected["expected_counts"]
        assert region.meta["hv"] == 1486.69
        assert region.meta["counts_unit"] == "counts"


def test_metadata_keeps_counts_tf_auxiliary_and_conservative_identity():
    regions = read_dset(SOURCE)
    assert [r.meta["scans"] for r in regions] == [1, 1, 25]
    assert all(r.meta["dwell_time"] == .1 for r in regions)
    assert len({sample_key(r) for r in regions}) == 3
    assert [orbital_name(r) for r in regions] == ["scratch", "Si2p", "C1s"]
    assert "N1s" in regions[0].meta["import_warning"]
    assert regions[0].meta["kratos_auxiliary_objects"][0]["fields"]["3279"]["value"] == 900
    for region in regions:
        meta = region.meta
        assert meta["source_path"] == str(SOURCE.resolve())
        assert "major2" in meta["reader"] and meta["identity_warning"]
        assert meta["source_axis"] == "kinetic"
        assert meta["transmission_function"]["applied"] is False
        assert len(meta["transmission_function"]["values"]) == 24
        assert meta["kratos_object"]["fields"]["3112"]["value"] == -4.33


def test_roundtrip_preserves_exact_arrays_fields_and_identity(tmp_path):
    regions = read_dset(SOURCE)
    path = save_workspace(tmp_path / "snapshot.axp.json", regions, {}, [str(SOURCE)], {})
    restored = read_workspace(path)["regions"]
    for before, after in zip(regions, restored):
        np.testing.assert_array_equal(before.be, after.be)
        np.testing.assert_array_equal(before.counts, after.counts)
        assert before.meta == after.meta
        assert sample_key(before) == sample_key(after)


def test_same_names_and_different_paths_never_merge(tmp_path):
    data = bytearray(SOURCE.read_bytes())
    replace_text(data, 37, "C 1s", 3)
    regions = read_dset(changed(tmp_path, raw=data))
    assert [r.name for r in regions] == ["scratch", "C 1s", "C 1s"]
    assert len({sample_key(r) for r in regions}) == 3
    assert sample_key(regions[2]) != sample_key(read_dset(SOURCE)[2])


@pytest.mark.parametrize("label,step,expected", [
    ("Binding Energy", .1, 1476.69), ("Binding Energy", -.1, 1466.69),
    ("Kinetic Energy", .1, 0.0), ("Kinetic Energy", -.1, 10.0),
])
def test_axis_labels_and_both_directions_preserve_pairs(tmp_path, label, step, expected):
    data = bytearray(SOURCE.read_bytes())
    replace_text(data, 5, label)
    region = read_dset(changed(tmp_path, [(location(4)+4, ">d", step)], raw=data))[0]
    assert region.be[0] == pytest.approx(expected)
    source = ORACLE[0]["source_counts"]
    ascending = (label == "Binding Energy") == (step > 0)
    np.testing.assert_array_equal(region.counts, source if ascending else source[::-1])


def test_explicit_mg_reference_is_used_without_al_fallback(tmp_path):
    region = read_dset(changed(tmp_path, [(location(3080)+4, ">i", 0)]))[0]
    assert region.meta["hv"] == 1253.6
    np.testing.assert_allclose(region.be, np.asarray(ORACLE[0]["expected_be"]) + 1253.6 - 1486.69)


def test_be_does_not_require_source_and_cps_are_unchanged(tmp_path):
    data = bytearray(SOURCE.read_bytes())
    replace_text(data, 5, "Binding Energy")
    replace_text(data, 9, "CPS")
    data = remove_bytes(data, location(3080), 8)
    region = read_dset(changed(tmp_path, raw=data))[0]
    assert "hv" not in region.meta
    assert region.meta["intensity_unit"] == "CPS"
    np.testing.assert_array_equal(region.counts, ORACLE[0]["source_counts"])


@pytest.mark.parametrize("identifier", [3, 3080])
def test_missing_axis_or_source_rejected(tmp_path, identifier):
    length = 12 if identifier == 3 else 8
    data = remove_bytes(SOURCE.read_bytes(), location(identifier), length)
    with pytest.raises(ValueError, match="缺少"):
        read_dset(changed(tmp_path, raw=data))


@pytest.mark.parametrize("identifier,value,message", [
    (1, 2, "XPS"), (2, 4, "XPS"), (99, 0, "扫描"),
    (3011, 101, "点数"), (3080, 100, "枚举"), (3080, 2, "光源"),
])
def test_invalid_scalar_definitions(tmp_path, identifier, value, message):
    with pytest.raises(ValueError, match=message):
        read_dset(changed(tmp_path, [(location(identifier)+4, ">i", value)]))


@pytest.mark.parametrize("identifier,value", [(4, 0), (7, 0), (7, -1), (3, float("nan")),
                                                (4, float("inf")), (7, float("-inf"))])
def test_invalid_float_definitions(tmp_path, identifier, value):
    with pytest.raises(ValueError):
        read_dset(changed(tmp_path, [(location(identifier)+4, ">d", value)]))


@pytest.mark.parametrize("identifier,value,message", [
    (5, "Energy", "能量轴"), (6, "keV", "单位"), (8, "Other", "标签"),
    (9, "amps", "单位"), (37, "", "名称"),
])
def test_explicit_labels_are_required(tmp_path, identifier, value, message):
    data = bytearray(SOURCE.read_bytes())
    replace_text(data, identifier, value)
    with pytest.raises(ValueError, match=message):
        read_dset(changed(tmp_path, raw=data))


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_invalid_counts(tmp_path, value):
    with pytest.raises(ValueError):
        read_dset(changed(tmp_path, [(location(12)+8, ">f", value)]))


@pytest.mark.parametrize("size", [0, 1, 23, 1024, 1040, 2000, 2832, 2846, 12683])
def test_truncated_files(tmp_path, size):
    with pytest.raises(ValueError):
        read_dset(changed(tmp_path, raw=SOURCE.read_bytes()[:size]))


@pytest.mark.parametrize("offset,value,message", [
    (0, 0, "magic"), (4, 3, "版本"), (12, 1000, "布局"), (16, 1040, "布局"),
    (20, 0, "布局"), (20, 65, "布局"), (1024, 9, "动态"), (1036, 1036, "链接"),
    (1040+28*4, 1, "目录尾"), (1040+20, 3000, "分裂"),
    (2832, 0, "长度"), (2832, 1000000, "长度"), (2832, 557, "长度"),
    (2836, 2, "编号"), (2840, 1, "头标记"),
])
def test_invalid_header_directory_and_object_bounds(tmp_path, offset, value, message):
    with pytest.raises(ValueError, match=message):
        read_dset(changed(tmp_path, [(offset, ">I", value)]))


def test_overlapping_object_and_unexpected_tail(tmp_path):
    for data in [SOURCE.read_bytes()+b"tail", bytearray(SOURCE.read_bytes())]:
        if isinstance(data, bytearray):
            struct.pack_into(">II", data, 1040+28+20, 2832, 2832)
        with pytest.raises(ValueError, match="尾|重叠"):
            read_dset(changed(tmp_path, raw=data))


@pytest.mark.parametrize("identifier,value,message", [(3, 999999, "未知字段"),
    (3, 4, "重复字段"), (3, 5615, "层级"), (12, 5587, "传输函数")])
def test_unknown_duplicate_and_wrong_scope_fields(tmp_path, identifier, value, message):
    with pytest.raises(ValueError, match=message):
        read_dset(changed(tmp_path, [(location(identifier), ">I", value)]))


@pytest.mark.parametrize("identifier", [5, 12, 3013, 5615])
def test_oversized_string_or_numeric_arrays(tmp_path, identifier):
    with pytest.raises(ValueError, match="越界"):
        read_dset(changed(tmp_path, [(location(identifier)+4, ">I", 0xFFFFFFFF)]))


def test_bad_string_encoding_and_invalid_cursor_size(tmp_path):
    with pytest.raises(ValueError, match="编码"):
        read_dset(changed(tmp_path, [(location(5)+8, ">I", 0x110000)]))
    with pytest.raises(ValueError, match="越界"):
        Cursor(b"abcd", 0, 4).take(-1)


@pytest.mark.parametrize("offset,value", [
    (5216, 1), (5228, 5616), (5628, 1), (5632, 1), (3388, 1), (3392, 1),
])
def test_invalid_tree_markers_and_tf_order(tmp_path, offset, value):
    with pytest.raises(ValueError):
        read_dset(changed(tmp_path, [(offset, ">I", value)]))


def test_missing_end_marker_and_additional_tf_data(tmp_path):
    data = remove_bytes(SOURCE.read_bytes(), 3388, 8, 1)
    with pytest.raises(ValueError, match="结束标记"):
        read_dset(changed(tmp_path, raw=data))
    data = bytearray(SOURCE.read_bytes())
    struct.pack_into(">I", data, 3396, 2248)
    with pytest.raises(ValueError, match="额外层级"):
        read_dset(changed(tmp_path, raw=data))


@pytest.mark.parametrize("identifier,index,value", [(5615, 1, 0), (5616, 0, 0),
    (5616, 0, -1), (5616, 0, float("nan"))])
def test_transmission_validation(tmp_path, identifier, index, value):
    with pytest.raises(ValueError):
        read_dset(changed(tmp_path, [(location(identifier)+8+8*index, ">d", value)]))


def test_short_tf_and_missing_tf_are_handled(tmp_path):
    data = bytearray(SOURCE.read_bytes())
    struct.pack_into(">I", data, location(5616)+4, 23)
    data = remove_bytes(data, location(5616)+8+23*8, 8)
    with pytest.raises(ValueError, match="点数"):
        read_dset(changed(tmp_path, raw=data))
    start, end = location(5587), MANIFEST["objects"][1]["end"]
    data = remove_bytes(SOURCE.read_bytes(), start, end-start-8)
    region = read_dset(changed(tmp_path, raw=data))[0]
    assert "transmission_function" not in region.meta


def test_flags_and_auxiliary_semantics_are_checked(tmp_path):
    with pytest.raises(ValueError, match="采集标志"):
        read_dset(changed(tmp_path, [(1040+28, ">H", 8)]))
    with pytest.raises(ValueError, match="Time Delay"):
        read_dset(changed(tmp_path, [(location(38, 1)+4, ">i", 0)]))


def test_empty_spectrum_file_rejected(tmp_path):
    data = bytearray(SOURCE.read_bytes()[:3396])
    struct.pack_into(">I", data, 20, 1)
    data[1040+28:2832] = bytes(2832-1040-28)
    with pytest.raises(ValueError, match="没有"):
        read_dset(changed(tmp_path, raw=data))


def test_raw_decoder_preserves_known_field_scope():
    header, objects = parse_dset(SOURCE.read_bytes())
    assert header["major"] == 2
    assert objects[1].fields[5615]["scope"] == "transmission"
    assert objects[1].fields[12]["scope"] == "root"
