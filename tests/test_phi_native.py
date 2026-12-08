"""Native PHI acceptance: upstream raw oracle plus malformed binary boundaries."""
from pathlib import Path
import hashlib
import json
import struct
from operator import getitem

import h5py
import numpy as np
import pytest

from autoxps.core.context import orbital_name, sample_key, sample_label, source_sample_key
from autoxps.core.importers import sniff_and_import
from autoxps.core.importers.phi import read_phi, read_spe
from autoxps.core.importers.phi_binary import parse_traces
from autoxps.core.importers.phi_header import separate_header
from contracts import call, raises, require

DATA = Path(__file__).parent / "data" / "phi_native"


def native_file(tmp_path, *, frames=1, dtype="f4", profile=False, ascending=False,
                regions=2, newline="\r\n", unit=b"c/s", area_count=1, points=3):
    """A descriptor-addressed file with non-contiguous blocks and a decoy tail."""
    lines = ["SOFH", "Technique: XPS", f"FileType: {'DEPTHPRO' if profile else 'SPECTRUM'}",
             f"NoSpectralReg: {regions}", f"NoSpatialArea: {area_count}", "XraySource: Al 1486.6 mono"]
    if profile:
        lines.append(f"NoDPDataCyc: {frames}")
    for index in range(regions):
        start, stop = (280, 282) if ascending else (282, 280)
        step = f"{(stop - start) / (points - 1):.10g}"
        lines += [f"SpectralRegDef: {index+1} {index+1} {'C1s' if index == 0 else 'O1s'} 6 {points} {step} {start} {stop}",
                  f"SpectralRegDef2: {index+1} 2.0 10 0 4 180"]
    lines += [f"SpatialAreaDef: {index+1} 1 1 (0 0 0)" for index in range(area_count)]
    count = regions * area_count
    binary = bytearray(struct.pack("<4I", 1, count, count * 96, 16) + b"\0" * (count * 96))
    for index in range(count):
        binary.extend(b"PADDING!")
        offset = len(binary)
        values = np.arange(frames * points, dtype=float).reshape(frames, points) + 100 * (index + 1)
        payload = values.astype("<" + dtype).tobytes()
        binary.extend(payload)
        base = 16 + 96 * index
        words = [index + 1, 1, index % area_count + 1, index // area_count + 1, 1, points, frames] + [0] * 17
        words[19:21] = [len(payload), offset]
        struct.pack_into("<24I", binary, base, *words)
        binary[base + 32:base + 36] = b"pnt\0"
        binary[base + 40:base + 44] = b"cyc\0" if profile else b"sar\0"
        binary[base + 56:base + 72] = (unit + b"\0\xff" * 16)[:16]
        binary[base + 72:base + 76] = dtype.encode() + b"\0\xff"
    binary.extend(np.array([999., 999., 999.], dtype="<f4").tobytes())
    path = tmp_path / ("native.pro" if profile else "native.spe")
    path.write_bytes((newline.join(lines + ["EOFH", ""])).encode() + binary)
    return path


def mutate(path, *, text=None, word=None, field=None):
    packed = call(separate_header, path.read_bytes())
    header, binary = call(getitem, packed, 0), call(getitem, packed, 1)
    if text:
        header = text(header)
    binary = bytearray(binary)
    if word:
        offset, value = word
        struct.pack_into("<I", binary, offset, value)
    if field:
        offset, value = field
        binary[offset:offset + len(value)] = value
    path.write_bytes(header.encode() + b"\r\nEOFH\r\n" + binary)
    return path


def test_public_fixture_provenance():
    manifest = json.loads((DATA / "manifest.json").read_text())
    for entry in manifest["files"]:
        raw = (DATA / entry["path"]).read_bytes()
        assert len(raw) == entry["bytes"]
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]


@pytest.mark.parametrize("filename,reference,total", [
    ("SnO2_10nm.spe", "phi_spe_ref.nxs", 1),
    ("SnO2_10nm_1.pro", "phi_pro_ref.nxs", 84),
])
def test_every_public_sample_matches_stored_upstream_raw_reference(filename, reference, total):
    regions = call(sniff_and_import, DATA / filename)
    assert len(regions) == total
    with h5py.File(DATA / reference) as expected:
        for region in regions:
            group = call(getitem, expected, region.name)
            raw = np.atleast_2d(group["instrument/electronanalyzer/detector/raw_data/raw"][...])
            frame = call(getitem, region.meta, "phi_frame_index")
            np.testing.assert_array_equal(region.counts, raw[frame, ::-1])
            np.testing.assert_allclose(region.be, group["data/energy"][...][::-1], atol=3e-13)
            assert call(getitem, region.meta, "intensity_unit") == "c/s"
            assert call(getitem, region.meta, "hv") == 1486.6


def test_profile_cycles_isolate_samples_and_retain_auxiliary_descriptors():
    regions = call(read_phi, DATA / "SnO2_10nm_1.pro")
    assert len({call(sample_key, region) for region in regions}) == 21
    for cycle in range(21):
        current = [region for region in regions if call(getitem, region.meta, "cycle_index") == cycle]
        assert len(current) == 4
        assert len({call(sample_key, region) for region in current}) == 1
        label = call(sample_label, current[0])
        require(isinstance(label, str), "样本名称应是文本")
        assert "剖析循环" in label
    assert call(orbital_name, regions[21]) == "C1s"
    extras = call(getitem, regions[0].meta, "phi_auxiliary_traces")
    assert [(call(getitem, item, "unit"), call(getitem, item, "points"), call(getitem, item, "stored_frames"))
            for item in extras] == [("s", 21, 4), ("c/s * eV", 21, 4)]
    assert all("phi_auxiliary_traces" not in region.meta for region in regions[1:])
    assert all("depth_nm" not in region.meta for region in regions)


@pytest.mark.parametrize("dtype", ["f4", "f8"])
@pytest.mark.parametrize("ascending,newline", [(False, "\r\n"), (True, "\n")])
def test_offsets_precision_frames_axis_and_no_second_scan_normalization(tmp_path, dtype, ascending, newline):
    path = native_file(tmp_path, frames=3, dtype=dtype, ascending=ascending, newline=newline, profile=True)
    regions = call(read_phi, path)
    assert len(regions) == 6
    for index, region in enumerate(regions):
        expected = np.arange(3) + 100 * (index // 3 + 1) + 3 * (index % 3)
        np.testing.assert_array_equal(region.counts, expected if ascending else expected[::-1])
        assert region.name == ("C1s" if index < 3 else "O1s")
        assert call(getitem, region.meta, "scan_count") == 10
        assert call(getitem, call(getitem, region.meta, "phi_trace"), "dtype") == dtype
        assert call(getitem, region.meta, "cycle_index") == index % 3
        assert call(getitem, region.meta, "group") == f"位置 1 · 剖析循环 {index % 3 + 1}"
        assert call(getitem, call(getitem, region.meta, "source_axis_definition"), "start") == (280 if ascending else 282)
        assert call(sample_key, region) == source_sample_key(path, "area:1", f"frame:{index % 3}")
    assert len({call(sample_key, region) for region in regions}) == 3
    raises(ValueError, read_spe, path, match="read_phi")


def test_single_native_api_and_missing_photon_energy(tmp_path):
    path = native_file(tmp_path, regions=1)
    mutate(path, text=lambda value: value.replace("XraySource: Al 1486.6 mono", "Comment: no photon energy"))
    result = call(read_spe, path)
    assert result.name == "C1s" and "hv" not in result.meta
    assert "legacy_warning" not in result.meta


@pytest.mark.parametrize("offset,value,message", [
    (0, 2, "全局头"), (4, 0, "全局头"), (12, 4, "全局头"),
    (8, 1, "descriptor"), (4, 100000, "descriptor"), (4, 100_001, "trace 数量"),
    (16 + 20, 0, "帧数"), (16 + 24, 0, "帧数"),
    (16 + 20, 50_000_001, "帧数"), (16 + 76, 1, "字节数"),
    (16 + 80, 4, "偏移"), (16 + 80, 100000, "截断"),
    (16 + 12, 55, "编号"), (16 + 16, 8, "顺序"),
])
def test_rejects_corrupt_descriptor_fields(tmp_path, offset, value, message):
    path = mutate(native_file(tmp_path), word=(offset, value))
    raises(ValueError, read_phi, path, match=message)


@pytest.mark.parametrize("offset,value,message", [
    (16 + 72, b"i4\0\0", "类型"), (16 + 56, b"A\0", "单位"),
    (16 + 72, b"\xff4\0\0", "ASCII"),
])
def test_rejects_unknown_unit_or_dtype(tmp_path, offset, value, message):
    raises(ValueError, read_phi, mutate(native_file(tmp_path), field=(offset, value)), match=message)


def test_rejects_overlapping_trace_ranges_and_truncated_binary(tmp_path):
    path = native_file(tmp_path)
    packed = call(separate_header, path.read_bytes())
    _, binary = call(getitem, packed, 0), call(getitem, packed, 1)
    first_offset = struct.unpack_from("<I", binary, 96)[0]
    mutate(path, word=(16 + 96 + 80, first_offset))
    raises(ValueError, read_phi, path, match="重叠")
    raises(ValueError, parse_traces, b"\0" * 8, match="全局头被截断")
    raises(ValueError, parse_traces, struct.pack("<4I", 1, 1, 96, 16), match="descriptor")


@pytest.mark.parametrize("before,after,message", [
    ("SPECTRUM", "IMAGE", "FileType"), ("Technique: XPS", "Technique: AES", "Technique"),
    ("NoSpectralReg: 2", "NoSpectralReg: 1", "数量"),
    ("NoSpectralReg: 2", "NoSpectralReg: x", "正整数"),
    ("NoSpectralReg: 2", "NoSpectralReg: 0", "范围"), ("NoSpectralReg: 2", "NoSpectralReg: 4097", "范围"),
    ("NoSpectralReg: 2", "NoSpectralReg: 2\nNoSpectralReg: 2", "重复"),
    ("NoSpatialArea: 1", "NoSpatialArea: 2", "SpatialAreaDef"), ("NoSpatialArea: 1", "NoSpatialArea: 4097", "范围"),
    ("SpatialAreaDef: 1 1 1 (0 0 0)", "SpatialAreaDef: 10000001 1 1 (0 0 0)", "范围"),
    ("XraySource: Al 1486.6 mono", "XraySource: Al", "不完整"),
    ("1486.6", "nan", "有限正值"),
    ("6 3 -1 282 280", "6 3 -1 282 282", "能量轴"),
    ("6 3 -1 282 280", "6 3 -1 282 278", "步长"),
    ("6 3 -1 282 280", "6 3 -1 nan 280", "能量轴"),
    ("6 3 -1 282 280", "6 1 -1 282 280", "能量轴"),
    ("6 3 -1 282 280", "6 3", "不完整"),
    ("SpectralRegDef2: 1 2.0 10 0 4 180", "SpectralRegDef2: 1", "不完整"),
    ("SpectralRegDef2: 2", "SpectralRegDef2: 1", "编号重复"),
])
def test_rejects_inconsistent_header(tmp_path, before, after, message):
    path = mutate(native_file(tmp_path), text=lambda value: value.replace(before, after))
    raises(ValueError, read_phi, path, match=message)


def test_rejects_unknown_multiarea_and_inconsistent_profile_cycle_count(tmp_path):
    raises(ValueError, read_phi, native_file(tmp_path, area_count=2), match="多位置")
    path = native_file(tmp_path, profile=True, frames=3)
    mutate(path, text=lambda value: value.replace("NoDPDataCyc: 3", "NoDPDataCyc: 2"))
    raises(ValueError, read_phi, path, match="NoDPDataCyc")


@pytest.mark.parametrize("value", [-1., float("nan"), float("inf")])
def test_invalid_counts_fail_without_clipping(tmp_path, value):
    path = native_file(tmp_path, regions=1)
    packed = call(separate_header, path.read_bytes())
    _, binary = call(getitem, packed, 0), call(getitem, packed, 1)
    offset = struct.unpack_from("<I", binary, 96)[0]
    mutate(path, field=(offset, struct.pack("<f", value)))
    raises(ValueError, read_phi, path, match="负值|有限")


def test_legacy_single_api_warns_but_dispatch_rejects_tail_only(tmp_path):
    path = tmp_path / "legacy.spe"
    path.write_bytes(b"SOFH\r\nSpectralRegDef: 1 1 C1s 6 3 -1 282 280\r\nEOFH\r\n" +
                     np.array([1., 2., 3.], dtype="<f4").tobytes())
    assert "legacy_warning" in call(read_spe, path).meta
    raises(ValueError, sniff_and_import, path)


def test_header_delimiter_preserves_bytes_and_old_pc_comment():
    packed = call(separate_header, b"SOFH\nComment: \xff\nEOFH\n\n\r\0tail")
    text, payload = call(getitem, packed, 0), call(getitem, packed, 1)
    assert "\xff" in text
    assert payload == b"\n\r\0tail"
    for raw in (b"SOFH\nEOFH", b"BAD\nEOFH\n"):
        raises(ValueError, separate_header, raw, match="EOFH")


def test_descriptor_point_mismatch_and_unmatched_extra_spectrum(tmp_path):
    path = native_file(tmp_path)
    mutate(path, text=lambda value: value.replace("6 3 -1 282 280", "6 5 -0.5 282 280"))
    raises(ValueError, read_phi, path, match="点数不一致")
    path = native_file(tmp_path)
    mutate(path, text=lambda value: value.replace("NoSpectralReg: 2", "NoSpectralReg: 1").replace(
        "SpectralRegDef: 2 2 O1s 6 3 -1 282 280", "Removed: definition"))
    raises(ValueError, read_phi, path, match="额外谱")


def test_too_few_descriptors_for_defined_regions(tmp_path):
    path = native_file(tmp_path, regions=1)
    mutate(path, text=lambda value: value.replace("NoSpectralReg: 1", "NoSpectralReg: 2") +
           "\nSpectralRegDef: 2 2 O1s 6 3 -1 282 280")
    raises(ValueError, read_phi, path, match="数量小于")


@pytest.mark.parametrize("label", [b"sar\0", b"reg\0", b"foo\0"])
def test_profile_requires_cycle_dimension(tmp_path, label):
    path = native_file(tmp_path, profile=True, frames=3)
    mutate(path, field=(16 + 40, label))
    raises(ValueError, read_phi, path, match="第二维")


def test_native_header_never_falls_back_after_damaged_binary_header(tmp_path):
    path = native_file(tmp_path, regions=1)
    mutate(path, field=(0, struct.pack("<4I", 2, 0, 0, 0)))
    raises(ValueError, read_spe, path, match="全局头")


def test_multiarea_frames_keep_regions_together_and_areas_apart(tmp_path):
    path = native_file(tmp_path, frames=2)
    mutate(path, text=lambda value: value.replace("NoSpatialArea: 1", "NoSpatialArea: 2") +
           "\nSpatialAreaDef: 2 Point2 1 (0 0 0)")
    regions = call(read_phi, path)
    assert len(regions) == 4
    assert call(sample_key, regions[0]) == call(sample_key, regions[2])
    assert call(sample_key, regions[1]) == call(sample_key, regions[3])
    assert call(sample_key, regions[0]) != call(sample_key, regions[1])
    np.testing.assert_array_equal(regions[1].counts, [105, 104, 103])
    assert [call(getitem, r.meta, "phi_area_id") for r in regions] == [1, 2, 1, 2]
    assert [call(getitem, r.meta, "group") for r in regions] == ["位置 1 · 帧 1", "位置 2 · 帧 2"] * 2
    assert call(sample_key, regions[0]) == source_sample_key(path, "area:1", "frame:0")
    assert call(sample_key, regions[1]) == source_sample_key(path, "area:2", "frame:0")


def test_sar_dimension_cannot_invent_undeclared_positions(tmp_path):
    raises(ValueError, read_phi, native_file(tmp_path, frames=3), match="位置数量")


def test_raw_point_axis_direction_cannot_disagree_with_step(tmp_path):
    path = native_file(tmp_path)
    mutate(path, text=lambda value: value.replace("3 -1 282 280", "3 1 282 280"))
    raises(ValueError, read_phi, path, match="方向")


def test_strict_point_reader_rejects_processed_pixel_axis(tmp_path):
    path = native_file(tmp_path, regions=1)
    mutate(path, field=(16 + 32, b"pix\0"))
    raises(ValueError, read_phi, path, match="未验证的谱维度")


def test_profile_multiarea_requires_verified_mapping(tmp_path):
    path = native_file(tmp_path, profile=True, frames=3)
    mutate(path, text=lambda value: value.replace("NoSpatialArea: 1", "NoSpatialArea: 2") +
           "\nSpatialAreaDef: 2 Point2 1 (0 0 0)")
    raises(ValueError, read_phi, path, match="多位置帧映射")


def test_integer_auxiliary_dtype_is_not_a_spectrum(tmp_path):
    raises(ValueError, read_phi, native_file(tmp_path, dtype="u1"), match="浮点强度")


def test_single_region_multi_cycle_requires_list_api(tmp_path):
    path = native_file(tmp_path, regions=1, profile=True, frames=3)
    raises(ValueError, read_spe, path, match="3 条谱")


TAIL_COUNTS = np.array([1., 2., 3.], dtype="<f4").tobytes()


@pytest.mark.parametrize("payload", [
    struct.pack("<4I", 1, 0, 0, 0) + TAIL_COUNTS,     # 全局头标记为 1
    struct.pack("<4I", 2, 0, 0, 16) + TAIL_COUNTS,    # 头长度字段为 16
    struct.pack("<4I", 2, 2, 192, 0) + TAIL_COUNTS,   # descriptor 表长度 = 96 × 2
    struct.pack("<4I", 2, 1, 96, 0) + TAIL_COUNTS,    # descriptor 表长度 = 96 × 1
    struct.pack("<4I", 1, 0, 0, 0),                   # 二进制部分恰好 16 字节
])
def test_native_table_header_without_native_text_never_falls_back_to_the_tail(tmp_path, payload):
    """头里没有原生的位置/版本字段、但二进制部分以原生的全局表头开头：仍按原生文件校验，损坏就报错，
    不退回“按尾部 float32 计数”的旧读取方式。"""
    path = tmp_path / "damaged.spe"
    path.write_bytes(b"SOFH\r\nSpectralRegDef: 1 1 C1s 3 3 -1 282 280\r\nEOFH\r\n" + payload)
    raises(ValueError, read_spe, path, match="FileType")


def test_single_api_counts_region_definitions_before_reading_any_data(tmp_path):
    """旧单谱 API：两个谱区定义在读数据之前就报“多个谱区”；没有谱区定义时报缺少定义。"""
    raises(ValueError, read_spe, native_file(tmp_path), match="多个谱区")
    path = tmp_path / "nodefs.spe"
    path.write_bytes(b"SOFH\r\nComment: no definitions\r\nEOFH\r\n" + TAIL_COUNTS)
    raises(ValueError, read_spe, path, match="缺少 SpectralRegDef")


@pytest.mark.parametrize("points,step", [(2, -2), (11, -0.2)])
def test_two_point_and_fine_step_regions_are_valid_spectra(tmp_path, points, step):
    """两点谱与步长 0.2 eV 的窄谱（步长 × 能量范围 = 0.4）都是合法谱：点数下限是 2，步长方向检查不设幅度下限。"""
    regions = call(read_phi, native_file(tmp_path, points=points))
    assert [region.name for region in regions] == ["C1s", "O1s"]
    for index, region in enumerate(regions):
        np.testing.assert_array_equal(region.counts, np.arange(points)[::-1] + 100 * (index + 1))  # 轴降序存储，升序读出
        assert call(getitem, call(getitem, region.meta, "source_axis_definition"), "step") == pytest.approx(step)


def test_declared_step_that_disagrees_with_the_endpoints_is_reported_not_corrected(tmp_path):
    """头里的步长与端点、点数不一致（差不超过半个步长，仍被接受）时，轴仍按 start/stop/点数重建，
    并记下警告与按步长推算的终点；一致的文件没有这条警告。"""
    path = native_file(tmp_path)
    assert all("axis_warning" not in region.meta for region in call(read_phi, path))
    mutate(path, text=lambda value: value.replace("6 3 -1 282 280", "6 3 -1.3 282 280"))
    for region in call(read_phi, path):
        assert call(getitem, region.meta, "axis_warning") == "声明步长与端点不一致；沿用原导入契约按 start/stop/点数重建，未猜测校准"
        assert call(getitem, region.meta, "step_implied_stop") == pytest.approx(279.4)
        np.testing.assert_array_equal(region.be, [280.0, 281.0, 282.0])


@pytest.mark.parametrize("step,accepted", [(-0.8, True), (-1.3, True), (-1.8, False)])
def test_declared_step_may_differ_from_the_spacing_by_at_most_half_a_step(tmp_path, step, accepted):
    """步长与“端点间距 ÷（点数 − 1）”之差正好等于半个步长（0.8）或小于它（1.3）时接受，超过它（1.8）时报
    “点数、步长与能量端点不一致”。"""
    path = mutate(native_file(tmp_path), text=lambda value: value.replace("6 3 -1 282 280", f"6 3 {step} 282 280"))
    if accepted:
        assert len(call(read_phi, path)) == 2
    else:
        raises(ValueError, read_phi, path, match="步长与能量端点不一致")


def test_scan_count_definition_needs_only_identifier_and_count(tmp_path):
    """SpectralRegDef2 只要求编号、取值和扫描次数三项，其余字段可以省略。"""
    path = mutate(native_file(tmp_path), text=lambda value: value.replace("2.0 10 0 4 180", "2.0 10"))
    assert [call(getitem, region.meta, "scan_count") for region in call(read_phi, path)] == [10, 10]


def test_region_identifier_is_the_first_token_even_when_the_second_token_differs(tmp_path):
    """谱区定义的编号取第一个词；第二个词与编号不同不影响，descriptor 按第一个词对应。"""
    path = mutate(native_file(tmp_path), text=lambda value: value.replace(
        "SpectralRegDef: 1 1 C1s", "SpectralRegDef: 1 7 C1s").replace("SpectralRegDef: 2 2 O1s", "SpectralRegDef: 2 9 O1s"))
    assert [region.name for region in call(read_phi, path)] == ["C1s", "O1s"]


def test_duplicate_identifiers_are_rejected_even_when_the_count_matches(tmp_path):
    """编号重复但条数相符：区域定义与位置定义都按重复报错。"""
    path = mutate(native_file(tmp_path), text=lambda value: value.replace("SpectralRegDef: 2 2 O1s", "SpectralRegDef: 1 2 O1s"))
    raises(ValueError, read_phi, path, match="SpectralRegDef 数量不符或编号重复")
    path = mutate(native_file(tmp_path), text=lambda value: value.replace("NoSpatialArea: 1", "NoSpatialArea: 2") +
                  "\nSpatialAreaDef: 1 Again 1 (0 0 0)")
    raises(ValueError, read_phi, path, match="编号重复")


@pytest.mark.parametrize("line,hv", [("XraySource: Al 1486.6", 1486.6), ("XraySource: HeII 0.5", 0.5)])
def test_photon_energy_needs_only_a_name_and_a_finite_positive_number(tmp_path, line, hv):
    """XraySource 只要求名称与数值两项；数值只要求为有限正数（0.5 也接受）。"""
    path = mutate(native_file(tmp_path, regions=1), text=lambda value: value.replace("XraySource: Al 1486.6 mono", line))
    assert call(getitem, call(read_spe, path).meta, "hv") == hv


def test_total_stored_values_are_limited_by_the_product_of_points_and_frames(tmp_path):
    """单个 trace 的总点数（点数 × 帧数）超过 5000 万时在读数据之前就报错，而不是按点数与帧数之比判断。"""
    path = mutate(native_file(tmp_path), word=(16 + 20, 30_000_000))
    mutate(path, word=(16 + 24, 2))
    mutate(path, word=(16 + 76, 240_000_000))
    raises(ValueError, read_phi, path, match="点数或存储帧数异常")
