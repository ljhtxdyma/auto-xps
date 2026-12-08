"""Thermo 已验证单谱布局、明确语义与源能量 provenance 的完整性回归。"""
from pathlib import Path
import shutil
import struct

from operator import getitem

import numpy as np
import olefile
import openpyxl
import pytest

from autoxps.core.importers.avantage import read_avantage
from autoxps.core.importers import vgd
from autoxps.core.importers.vgd_properties import _source_property, positive_energy, source_metadata
from contracts import call, raises

DATA = Path(__file__).parent / "data"
VGD = DATA / "thermo/4/Group/Cu2p Scan.VGD"
PROPERTY = "\x05Q5nw4m3lIjudbfwyAayojlptCa"
REAL_VGDS = sorted(DATA.rglob("*.VGD"))
VALUES = [16777217.125, .123456789123456, 7.000000019]


def _sheet(ws, *, be=(283.125, 282.125, 281.125), unit="Counts / s"):
    ws.title = "C1s Scan"
    for address, value in {"A7": "Axis", "B7": "Energy", "C7": "Elements=", "D7": len(be),
                           "A15": "Binding Energy (E)", "A16": "eV", "C16": unit}.items():
        ws[address] = value
    for index, (energy, counts) in enumerate(zip(be, VALUES, strict=True), 17):
        ws.cell(index, 1, energy)
        ws.cell(index, 3, counts)


def _workbook(tmp_path, edits=None, *, be=(283.125, 282.125, 281.125), unit="Counts / s"):
    wb = openpyxl.Workbook()
    _sheet(wb.active, be=be, unit=unit)
    for address, value in (edits or {}).items():
        wb.active[address] = value
    path = tmp_path / "spectrum.xlsx"
    wb.save(path)
    wb.close()
    return path


@pytest.mark.parametrize("be", [(283.125, 282.125, 281.125), (281.125, 282.125, 283.125)])
@pytest.mark.parametrize("unit,expected", [("Counts / s", "counts/s"), ("CPS", "counts/s"),
                                           ("Counts per Second", "counts/s"), ("Counts", "counts")])
def test_excel_preserves_pairs_precision_and_declared_units(tmp_path, be, unit, expected):
    region = call(getitem, call(read_avantage, _workbook(tmp_path, be=be, unit=unit)), 0)
    order = np.argsort(be)
    np.testing.assert_array_equal(region.be, np.asarray(be)[order])
    np.testing.assert_array_equal(region.counts, np.asarray(VALUES)[order])
    assert region.name == "C1s"
    assert region.meta["counts_unit"] == expected and region.meta["energy_unit"] == "eV"
    assert region.meta["original_axis"] == "Binding Energy (E)"
    assert "hv" not in region.meta
    assert region.meta["import_warnings"]


@pytest.mark.parametrize("edits", [{"A15": "Kinetic Energy (E)"}, {"A15": "Unknown coordinate"},
                                    {"A16": "keV"}, {"A16": None}, {"B7": "Etch Time"},
                                    {"C16": "Transmission"}, {"C16": None}, {"A15": "Binding Energy (J)"},
                                    {"A10": "Kinetic Energy (E)"}, {"A10": "Axis"}])
def test_excel_unknown_kinetic_scaled_or_multiple_axes_are_rejected(tmp_path, edits):
    raises(ValueError, read_avantage, _workbook(tmp_path, edits), match="Avantage")


@pytest.mark.parametrize("value", ["broken", None, "=1+1", True, "#VALUE!"])
@pytest.mark.parametrize("address", ["A18", "C18"])
def test_excel_damaged_data_row_is_not_dropped(tmp_path, address, value):
    raises(ValueError, read_avantage, _workbook(tmp_path, {address: value}), match="第 18 行")


@pytest.mark.parametrize("value", ["3", 3.5, -1, 1, True, None])
def test_excel_invalid_point_declaration_is_rejected(tmp_path, value):
    raises(ValueError, read_avantage, _workbook(tmp_path, {"D7": value}), match="Avantage")


@pytest.mark.parametrize("count", [2, 4, 0])
def test_excel_declared_count_must_match_whole_data_block(tmp_path, count):
    raises(ValueError, read_avantage, _workbook(tmp_path, {"D7": count}), match="Avantage")


@pytest.mark.parametrize("address", ["B17", "D17", "E17", "H17", "M17"])
def test_excel_additional_channels_or_dimensions_are_rejected(tmp_path, address):
    raises(ValueError, read_avantage, _workbook(tmp_path, {address: 918.125}), match="额外列")


def test_excel_numeric_metadata_before_the_table_does_not_become_a_data_point(tmp_path):
    region = call(getitem, call(read_avantage, _workbook(tmp_path, {"A13": 500., "C13": 12345.})), 0)
    assert region.n_points == 3
    np.testing.assert_array_equal(region.counts, VALUES[::-1])


def test_excel_real_fixture_declared_arrays_are_unchanged():
    path = DATA / "Ag_Metal_Avantage.xlsx"
    regions = call(read_avantage, path)
    assert [region.name for region in regions] == ["Survey", "O1s", "C1s", "Ag3d"]
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    for region, sheet in zip(regions, ["Survey", "O1s Scan", "C1s Scan", "Ag3d Scan"], strict=True):
        rows = list(wb[sheet].iter_rows(min_row=17, max_col=3, values_only=True))
        np.testing.assert_array_equal(region.be, [row[0] for row in rows][::-1])
        np.testing.assert_array_equal(region.counts, [row[2] for row in rows][::-1])
        assert region.meta["counts_unit"] == "counts/s"
    wb.close()


def test_excel_empty_tables_skip_but_bad_declared_spectrum_cannot_hide(tmp_path):
    path = _workbook(tmp_path)
    wb = openpyxl.load_workbook(path)
    wb.create_sheet("Empty Scan")
    zero = wb.create_sheet("Zero Scan")
    for address, value in {"A7": "Axis", "B7": "Energy", "C7": "Elements=", "D7": 0}.items():
        zero[address] = value
    wb.create_sheet("Notes")["A1"] = "Not a spectrum"
    wb.save(path)
    assert len(call(read_avantage, path)) == 1
    broken = wb.create_sheet("O1s Scan")
    _sheet(broken)
    broken.title = "O1s Scan"
    broken["C18"] = "broken"
    wb.save(path)
    wb.close()
    raises(ValueError, read_avantage, path, match="第 18 行")


def test_excel_headers_may_move_without_reinterpreting_numeric_rows(tmp_path):
    path = _workbook(tmp_path)
    wb = openpyxl.load_workbook(path)
    wb.active.insert_rows(1, 4)
    wb.save(path)
    wb.close()
    assert call(getitem, call(read_avantage, path), 0).n_points == 3


def test_excel_numeric_sheet_without_avantage_declarations_is_rejected(tmp_path):
    raises(ValueError, read_avantage, _workbook(tmp_path, {"A7": "Something else"}), match="表头")


def test_excel_truncated_unit_row_is_rejected(tmp_path):
    path = _workbook(tmp_path)
    wb = openpyxl.load_workbook(path)
    wb.active.delete_rows(16, 4)
    wb.save(path)
    wb.close()
    raises(ValueError, read_avantage, path, match="单位行")


@pytest.mark.parametrize("path", REAL_VGDS, ids=lambda path: str(path.relative_to(DATA)))
def test_all_real_vgd_files_match_independent_raw_array_calculation(path):
    # Independent byte extraction: neither production axis nor source helpers are used.
    with olefile.OleFileIO(str(path)) as ole:
        counts = np.frombuffer(ole.openstream("VGData").read(), dtype="<f8")
        space = ole.openstream("VGSpaceAxes").read()
        start, step = struct.unpack_from("<dd", space, 30)
    expected_be = 1486.6800537109375 - (start + step * np.arange(len(counts)))
    order = np.argsort(expected_be)
    region = call(vgd.read_vgd_file, path)
    np.testing.assert_array_equal(region.be, expected_be[order])
    np.testing.assert_array_equal(region.counts, counts[order])
    assert region.meta["hv"] == 1486.6800537109375
    assert region.meta["hv_source"] == "vgd-property:105"
    assert region.meta["counts_unit"] == "未声明"
    assert region.meta["import_warnings"]


def _source_slot(data):
    start = struct.unpack_from("<I", data, 44)[0]
    count = struct.unpack_from("<I", data, start + 4)[0]
    for index in range(count):
        entry = start + 8 + index * 8
        key, offset = struct.unpack_from("<II", data, entry)
        if key == 105:
            return entry, start + offset
    raise AssertionError("real fixture lacks source field")


def _modified_vgd(tmp_path, stream, mutate):
    path = tmp_path / "changed.VGD"
    shutil.copy2(VGD, path)
    with olefile.OleFileIO(str(path), write_mode=True) as ole:
        data = bytearray(ole.openstream(stream).read())
        mutate(data)
        ole.write_stream(stream, bytes(data))
    return path


@pytest.mark.parametrize("offset,value", [(0, 0), (4, 2), (8, 1), (12, 449), (16, 2), (20, 7)])
def test_vgd_data_axes_must_match_known_single_spectrum(tmp_path, offset, value):
    path = _modified_vgd(tmp_path, "VGDataAxes", lambda data: struct.pack_into("<i", data, offset, value))
    raises(ValueError, vgd.read_vgd_file, path, match="数据轴")


@pytest.mark.parametrize("offset", [0, 4, 8, 14, 20, 46, 47, 50])
def test_vgd_unknown_space_axis_layout_is_not_guessed(tmp_path, offset):
    path = _modified_vgd(tmp_path, "VGSpaceAxes", lambda data: data.__setitem__(offset, 255))
    raises(ValueError, vgd.read_vgd_file, path, match="空间轴")


@pytest.mark.parametrize("value", [0., -1., np.nan, np.inf, -np.inf, True, "unknown"])
def test_vgd_explicit_photon_energy_must_be_finite_positive(value):
    raises(ValueError, vgd.read_vgd_file, VGD, hv=value, match="光源能量")


def test_vgd_explicit_photon_energy_preserves_counts_and_records_source():
    original = call(vgd.read_vgd_file, VGD)
    explicit = call(vgd.read_vgd_file, VGD, hv=1253.6)
    np.testing.assert_allclose(explicit.be - original.be, 1253.6 - original.meta["hv"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(explicit.counts, original.counts)
    assert explicit.meta["hv_source"] == "explicit"


@pytest.mark.parametrize("value", [0., -1., np.nan, np.inf, -np.inf])
def test_vgd_present_invalid_source_field_cannot_fall_back(tmp_path, value):
    path = _modified_vgd(tmp_path, PROPERTY,
                         lambda data: struct.pack_into("<f", data, _source_slot(data)[1] + 4, value))
    raises(ValueError, vgd.read_vgd_file, path, match="光源能量")


def test_vgd_missing_source_field_falls_back_with_warning_and_no_decoy_scan(tmp_path):
    path = _modified_vgd(tmp_path, PROPERTY,
                         lambda data: struct.pack_into("<I", data, _source_slot(data)[0], 999999))
    region = call(vgd.read_vgd_file, path)
    assert region.meta["hv"] == 1486.6
    assert region.meta["hv_source"] == "fallback-al-ka"
    assert any("1486.6" in message for message in region.meta["import_warnings"])


def test_vgd_mg_source_is_not_overridden_by_unrelated_al_float(tmp_path):
    path = _modified_vgd(tmp_path, PROPERTY,
                         lambda data: struct.pack_into("<f", data, _source_slot(data)[1] + 4, 1253.6))
    with olefile.OleFileIO(str(path), write_mode=True) as ole:
        decoy = bytearray(ole.openstream("VGOverlayMarkers").read())
        struct.pack_into("<f", decoy, 0, 1488.)
        ole.write_stream("VGOverlayMarkers", bytes(decoy))
    region = call(vgd.read_vgd_file, path)
    assert region.meta["hv"] == float(np.float32(1253.6))
    assert region.meta["hv_source"] == "vgd-property:105"


def test_vgd_negative_step_keeps_counts_paired(tmp_path):
    path = _modified_vgd(tmp_path, "VGSpaceAxes", lambda data: struct.pack_into("<d", data, 38, -.1))
    with olefile.OleFileIO(str(path)) as ole:
        raw = np.frombuffer(ole.openstream("VGData").read(), dtype="<f8")
    np.testing.assert_array_equal(call(vgd.read_vgd_file, path).counts, raw)


@pytest.mark.parametrize("offset,kind,value,message", [
    (26,"<i",450,"不一致"), (26,"<i",0,"数值异常"),
    (30,"<d",np.nan,"数值异常"), (30,"<d",0.,"数值异常"), (30,"<d",-5.,"数值异常"), (30,"<d",2000.,"数值异常"),
    (38,"<d",0.,"数值异常"), (38,"<d",np.inf,"数值异常"), (38,"<d",10.,"数值异常"),
])
def test_vgd_invalid_axis_values_are_rejected(tmp_path, offset, kind, value, message):
    """点数与数据不符由另一条规则报出；数值范围这一条规则的两个上限（起始动能 2000 eV、步长 10 eV）本身就拒绝。"""
    path = _modified_vgd(tmp_path, "VGSpaceAxes", lambda data: struct.pack_into(kind, data, offset, value))
    raises(ValueError, vgd.read_vgd_file, path, match=message)


@pytest.mark.parametrize("change", ["byteorder", "format", "sets", "offset", "size", "count", "duplicate", "outside", "type", "truncated-value"])
def test_vgd_bad_property_directory_or_type_cannot_trigger_silent_fallback(tmp_path, change):
    def mutate(data):
        entry, position = _source_slot(data)
        edits = {"byteorder": (0, "<I", 0), "format": (28, "<I", 0), "sets": (24, "<I", 2),
                 "offset": (44, "<I", 12), "size": (48, "<I", 100000), "count": (52, "<I", 100000),
                 "duplicate": (56, "<I", 105), "outside": (entry + 4, "<I", len(data)),
                 "type": (position, "<I", 5), "truncated-value": (entry + 4, "<I", len(data) - 52)}
        offset, kind, value = edits[change]
        struct.pack_into(kind, data, offset, value)
    path = _modified_vgd(tmp_path, PROPERTY, mutate)
    raises(ValueError, vgd.read_vgd_file, path, match="属性|光源能量字段")


def test_missing_property_stream_is_an_explicit_compatibility_fallback():
    class Missing:
        def exists(self, name):
            return False
    meta = call(source_metadata, Missing(), None, 1486.6)
    assert meta["hv_source"] == "fallback-al-ka" and meta["import_warnings"]


@pytest.mark.parametrize("payload", [b"", b"\x00" * 48])
def test_truncated_property_header_is_rejected(payload):
    raises(ValueError, _source_property, payload, match="过短")


@pytest.mark.parametrize("size", [0, 8, 15, 17])
def test_incomplete_vgd_strength_stream_is_rejected(size):
    raises(ValueError, vgd._decode_counts, b"\x00" * size, match="数据点不足|长度")
    np.testing.assert_array_equal(call(vgd._decode_counts, struct.pack("<dd", 1.5, 2.5)), [1.5, 2.5])  # 两个点是最短的谱


@pytest.mark.parametrize("size", [0, 23, 32, 40])
def test_multidimensional_or_incomplete_data_axes_are_rejected(size):
    raises(ValueError, vgd._validate_data_axes, b"\x00" * size, 4, match="多维|未知")


def test_legacy_source_scan_api_keeps_al_mg_fallback_and_error_contracts():
    class Streams:
        def __init__(self, payload):
            self.payload = payload
        def listdir(self):
            return [["VGData"], ["large"], ["broken"], ["small"]]
        def get_size(self, name):
            if name == "broken":
                raise OSError("unreadable optional stream")
            return 30000 if name == "large" else len(self.payload)
        def openstream(self, name):
            from io import BytesIO
            return BytesIO(self.payload)
    assert call(vgd._scan_source_energy, Streams(struct.pack("<ff", 1253.6, 1486.68))) == float(np.float32(1486.68))
    assert call(vgd._scan_source_energy, Streams(struct.pack("<f", 1253.6))) == float(np.float32(1253.6))
    assert call(vgd._scan_source_energy, Streams(b"\x00" * 4)) == 1486.6


@pytest.mark.parametrize("address", ["E15", "E16", "B16", "H15", "H16"])
def test_excel_extra_channel_declaration_is_not_ignored_when_channel_is_empty(tmp_path, address):
    raises(ValueError, read_avantage, _workbook(tmp_path, {address: "Second channel"}), match="表头含额外")


def test_excel_data_outside_declared_block_and_first_columns_is_not_ignored(tmp_path):
    raises(ValueError, read_avantage, _workbook(tmp_path, {"H20": 500.}), match="数据块之后")


def test_vgd_explicit_hv_does_not_bypass_axis_layout_validation(tmp_path):
    path = _modified_vgd(tmp_path, "VGDataAxes", lambda data: struct.pack_into("<i", data, 4, 2))
    raises(ValueError, vgd.read_vgd_file, path, hv=1253.6, match="数据轴")


def test_excel_sideways_extra_axis_declaration_is_rejected(tmp_path):
    raises(ValueError, read_avantage, _workbook(tmp_path, {"E7": "Axis", "F7": "Etch Time"}), match="额外轴声明")


def test_vgd_source_field_cannot_alias_an_unrelated_property_value(tmp_path):
    def alias(data):
        source_entry, _ = _source_slot(data)
        base = struct.unpack_from("<I", data, 44)[0]
        count = struct.unpack_from("<I", data, base + 4)[0]
        entries = [struct.unpack_from("<II", data, base + 8 + index * 8) for index in range(count)]
        offset = next(offset for key, offset in entries if key == 404)
        struct.pack_into("<I", data, source_entry + 4, offset)
    path = _modified_vgd(tmp_path, PROPERTY, alias)
    raises(ValueError, vgd.read_vgd_file, path, match="重复")


def test_vgd_explicit_source_does_not_mask_a_corrupt_present_property_directory(tmp_path):
    path = _modified_vgd(tmp_path, PROPERTY, lambda data: struct.pack_into("<I", data, 44, 12))
    raises(ValueError, vgd.read_vgd_file, path, hv=1253.6, match="属性目录")


def test_excel_additional_axis_in_metadata_area_is_still_an_axis_declaration(tmp_path):
    raises(ValueError, read_avantage, _workbook(tmp_path, {"H7": "Axis", "I7": "Etch Time"}), match="额外轴声明")


FORMAT_ID = bytes.fromhex("f037eb595f28d1118ac5006097d69b02")
SOURCE_VALUE = struct.pack("<If", 4, 1253.6)  # 光源字段：类型 4，随后是 float32 取值


def _property_stream(entries, *, tail=b"", count=None):
    """最小的光源属性流：48 字节头（字节序标记、集合数、格式标识、目录偏移 48），
    随后是目录（长度、条数、各条的键与相对目录起点的偏移）和取值。"""
    header = b"\xfe\xff\x00\x00" + bytes(20) + struct.pack("<I", 1) + FORMAT_ID + struct.pack("<I", 48)
    table = struct.pack("<II", 0, 0) + b"".join(struct.pack("<II", key, offset) for key, offset in entries)
    section = bytearray(table + tail)
    struct.pack_into("<II", section, 0, len(section), count if count is not None else len(entries))
    return header + bytes(section)


def test_typed_source_property_directory_boundaries():
    """目录之后的第一个取值紧接目录（偏移等于目录长度）；最后一个取值可以只占 4 字节；
    空目录等于没有光源字段；偏移落进目录内、越出目录，或条数超过目录长度，都按目录错误报出。"""
    only = _property_stream([(105, 16)], tail=SOURCE_VALUE)
    assert call(_source_property, only) == float(np.float32(1253.6))
    last = _property_stream([(105, 24), (200, 32)], tail=SOURCE_VALUE + struct.pack("<I", 7))
    assert call(_source_property, last) == float(np.float32(1253.6))
    assert len(_property_stream([])) == 56
    assert call(_source_property, _property_stream([])) is None
    raises(ValueError, _source_property, _property_stream([(105, 8)], tail=SOURCE_VALUE), match="越界")
    raises(ValueError, _source_property, _property_stream([(105, 12)], tail=SOURCE_VALUE), match="越界")
    raises(ValueError, _source_property, _property_stream([(105, 25)], tail=SOURCE_VALUE + bytes(1)), match="越界")
    raises(ValueError, _source_property, _property_stream([(105, 16)], tail=SOURCE_VALUE, count=3), match="目录长度无效")
    assert call(positive_energy, 0.5) == 0.5 and call(positive_energy, 1) == 1.0


def test_vgd_property_directory_offset_needs_room_for_its_length_words(tmp_path):
    """目录偏移之后至少要有 8 字节放“长度、条数”：只剩 4 字节时报“目录偏移无效”，不是 struct.error。"""
    path = _modified_vgd(tmp_path, PROPERTY, lambda data: struct.pack_into("<I", data, 44, len(data) - 4))
    raises(ValueError, vgd.read_vgd_file, path, match="目录偏移")


def test_vgd_small_positive_start_ke_is_accepted(tmp_path):
    """起始动能只要求为正：0.5 eV 也接受，结合能整体平移，计数不变。"""
    with olefile.OleFileIO(str(VGD)) as ole:
        start = struct.unpack_from("<d", ole.openstream("VGSpaceAxes").read(), 30)[0]
    path = _modified_vgd(tmp_path, "VGSpaceAxes", lambda data: struct.pack_into("<d", data, 30, 0.5))
    region = call(vgd.read_vgd_file, path)
    np.testing.assert_allclose(region.be, call(vgd.read_vgd_file, VGD).be + start - 0.5)
    np.testing.assert_array_equal(region.counts, call(vgd.read_vgd_file, VGD).counts)


def test_legacy_source_scan_uses_half_open_al_and_mg_windows():
    """扫描窗口 (1480, 1490) 与 (1250, 1260) 两端不含：落在窗口内的值采用，恰好落在窗口外的不采用，回退 Al Kα。"""
    class Streams:
        def __init__(self, payload):
            self.payload = payload

        def listdir(self):
            return [["small"]]

        def get_size(self, name):
            return len(self.payload)

        def openstream(self, name):
            from io import BytesIO
            return BytesIO(self.payload)

    for value in (1480.5, 1489.5, 1250.5):
        assert call(vgd._scan_source_energy, Streams(struct.pack("<f", value))) == float(np.float32(value))
    for value in (1490.5, 1260.5):
        assert call(vgd._scan_source_energy, Streams(struct.pack("<f", value))) == 1486.6


def test_legacy_source_scan_reads_streams_of_at_most_20000_bytes():
    """不超过 20000 字节的属性流参与扫描，更大的不读；先遇到的 Al 窗口值优先于 Mg 窗口值。"""
    class Streams:
        def __init__(self, payloads):
            self.payloads = payloads

        def listdir(self):
            return [[name] for name in self.payloads]

        def get_size(self, name):
            return len(self.payloads[name])

        def openstream(self, name):
            from io import BytesIO
            return BytesIO(self.payloads[name])

    magnesium = bytes(19996) + struct.pack("<f", 1253.6)
    too_large = bytes(19992) + struct.pack("<f", 1488.0) + bytes(5)  # 诱饵按 4 字节对齐，读得到
    assert len(magnesium) == 20000 and len(too_large) == 20001
    assert call(vgd._scan_source_energy, Streams({"a": too_large, "b": magnesium})) == float(np.float32(1253.6))


def test_excel_headerless_sheet_with_exactly_two_numeric_pairs_is_rejected(tmp_path):
    """没有 Axis 表头、却正好有两行“能量, 强度”数值的工作表不能当作空表跳过。"""
    raises(ValueError, read_avantage, _workbook(tmp_path, {"A7": "Something else", "A19": None, "C19": None}), match="表头")


def test_excel_numbers_in_the_intensity_column_alone_are_not_numeric_pairs(tmp_path):
    """没有 Axis 表头、数值只在强度列的工作表是说明表：跳过它，照常读出其余的谱。"""
    path = _workbook(tmp_path)
    wb = openpyxl.load_workbook(path)
    notes = wb.create_sheet("Notes Scan")
    for row, (label, value) in enumerate([("Dwell", 100), ("Pass energy", 20), ("Scans", 5)], 17):
        notes.cell(row, 1, label)
        notes.cell(row, 3, value)
    wb.save(path)
    wb.close()
    assert [region.name for region in call(read_avantage, path)] == ["C1s"]


def test_excel_one_point_is_not_a_spectrum_and_two_points_are(tmp_path):
    """声明 1 个点（数据也只有一行）或 −1 个点都报“至少需要两个点”；两个点是一条合法的谱。"""
    single = {"D7": 1, "A18": None, "C18": None, "A19": None, "C19": None}
    raises(ValueError, read_avantage, _workbook(tmp_path, single), match="至少需要两个点")
    raises(ValueError, read_avantage, _workbook(tmp_path, {"D7": -1}), match="至少需要两个点")
    region = call(getitem, call(read_avantage, _workbook(tmp_path, {"D7": 2, "A19": None, "C19": None})), 0)
    np.testing.assert_array_equal(region.counts, np.asarray(VALUES[:2])[np.argsort((283.125, 282.125))])


def test_excel_axis_declaration_in_the_fifth_column_alone_is_rejected(tmp_path):
    """Axis 表头行 E–G 三列里任何一列有内容都是额外的轴声明。"""
    raises(ValueError, read_avantage, _workbook(tmp_path, {"E7": "Etch Time"}), match="额外轴声明")


@pytest.mark.parametrize("address", ["B15", "D16"])
def test_excel_header_cells_beside_the_declared_columns_are_rejected(tmp_path, address):
    """能量轴声明行的 B 列、单位行的 D 列都必须为空。"""
    raises(ValueError, read_avantage, _workbook(tmp_path, {address: "extra"}), match="表头含额外")


def test_excel_fully_occupied_row_after_the_declared_block_is_not_dropped(tmp_path):
    """声明点数之外、四个单元都有内容的行同样算“数据块之后还有数据”。"""
    edits = {"D7": 2, "A19": "Total", "B19": 1, "C19": 2, "D19": 3}
    raises(ValueError, read_avantage, _workbook(tmp_path, edits), match="数据块之后")


def test_excel_declared_points_without_any_data_row_report_truncation(tmp_path):
    """声明了点数、单位行之后却一行数据都没有：报“数据被截断”，而不是缺少单位行。"""
    path = _workbook(tmp_path)
    wb = openpyxl.load_workbook(path)
    wb.active.delete_rows(17, 3)
    wb.save(path)
    wb.close()
    raises(ValueError, read_avantage, path, match="截断")


def test_excel_energy_label_may_directly_follow_the_axis_header(tmp_path):
    """能量轴声明紧接在 Axis 表头下一行时同样能找到；表头上一行里形似声明的文字不算数。"""
    path = _workbook(tmp_path)
    wb = openpyxl.load_workbook(path)
    ws = wb.active
    ws.move_range("A15:C19", rows=-7)
    ws["A6"] = "Binding Energy (E)"
    wb.save(path)
    wb.close()
    assert call(getitem, call(read_avantage, path), 0).n_points == 3
