"""Thermo 已验证单谱布局、明确语义与源能量 provenance 的完整性回归。"""
from pathlib import Path
import shutil
import struct

import numpy as np
import olefile
import openpyxl
import pytest

from autoxps.core.importers.avantage import read_avantage
from autoxps.core.importers import vgd
from autoxps.core.importers.vgd_properties import _source_property, source_metadata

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
    region = read_avantage(_workbook(tmp_path, be=be, unit=unit))[0]
    order = np.argsort(be)
    np.testing.assert_array_equal(region.be, np.asarray(be)[order])
    np.testing.assert_array_equal(region.counts, np.asarray(VALUES)[order])
    assert region.name == "C1s"
    assert region.meta["counts_unit"] == expected and region.meta["energy_unit"] == "eV"
    assert "hv" not in region.meta
    assert region.meta["import_warnings"]


@pytest.mark.parametrize("edits", [{"A15": "Kinetic Energy (E)"}, {"A15": "Unknown coordinate"},
                                    {"A16": "keV"}, {"A16": None}, {"B7": "Etch Time"},
                                    {"C16": "Transmission"}, {"C16": None}, {"A15": "Binding Energy (J)"},
                                    {"A10": "Kinetic Energy (E)"}, {"A10": "Axis"}])
def test_excel_unknown_kinetic_scaled_or_multiple_axes_are_rejected(tmp_path, edits):
    with pytest.raises(ValueError, match="Avantage"):
        read_avantage(_workbook(tmp_path, edits))


@pytest.mark.parametrize("value", ["broken", None, "=1+1", True, "#VALUE!"])
@pytest.mark.parametrize("address", ["A18", "C18"])
def test_excel_damaged_data_row_is_not_dropped(tmp_path, address, value):
    with pytest.raises(ValueError, match="第 18 行"):
        read_avantage(_workbook(tmp_path, {address: value}))


@pytest.mark.parametrize("value", ["3", 3.5, -1, 1, True, None])
def test_excel_invalid_point_declaration_is_rejected(tmp_path, value):
    with pytest.raises(ValueError, match="Avantage"):
        read_avantage(_workbook(tmp_path, {"D7": value}))


@pytest.mark.parametrize("count", [2, 4, 0])
def test_excel_declared_count_must_match_whole_data_block(tmp_path, count):
    with pytest.raises(ValueError, match="Avantage"):
        read_avantage(_workbook(tmp_path, {"D7": count}))


@pytest.mark.parametrize("address", ["B17", "D17", "E17", "H17", "M17"])
def test_excel_additional_channels_or_dimensions_are_rejected(tmp_path, address):
    with pytest.raises(ValueError, match="额外列"):
        read_avantage(_workbook(tmp_path, {address: 918.125}))


def test_excel_numeric_metadata_before_the_table_does_not_become_a_data_point(tmp_path):
    region = read_avantage(_workbook(tmp_path, {"A13": 500., "C13": 12345.}))[0]
    assert region.n_points == 3
    np.testing.assert_array_equal(region.counts, VALUES[::-1])


def test_excel_real_fixture_declared_arrays_are_unchanged():
    path = DATA / "Ag_Metal_Avantage.xlsx"
    regions = read_avantage(path)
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
    assert len(read_avantage(path)) == 1
    broken = wb.create_sheet("O1s Scan")
    _sheet(broken)
    broken.title = "O1s Scan"
    broken["C18"] = "broken"
    wb.save(path)
    wb.close()
    with pytest.raises(ValueError, match="第 18 行"):
        read_avantage(path)


def test_excel_headers_may_move_without_reinterpreting_numeric_rows(tmp_path):
    path = _workbook(tmp_path)
    wb = openpyxl.load_workbook(path)
    wb.active.insert_rows(1, 4)
    wb.save(path)
    wb.close()
    assert read_avantage(path)[0].n_points == 3


def test_excel_numeric_sheet_without_avantage_declarations_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="表头"):
        read_avantage(_workbook(tmp_path, {"A7": "Something else"}))


def test_excel_truncated_unit_row_is_rejected(tmp_path):
    path = _workbook(tmp_path)
    wb = openpyxl.load_workbook(path)
    wb.active.delete_rows(16, 4)
    wb.save(path)
    wb.close()
    with pytest.raises(ValueError, match="单位行"):
        read_avantage(path)


@pytest.mark.parametrize("path", REAL_VGDS, ids=lambda path: str(path.relative_to(DATA)))
def test_all_real_vgd_files_match_independent_raw_array_calculation(path):
    # Independent byte extraction: neither production axis nor source helpers are used.
    with olefile.OleFileIO(str(path)) as ole:
        counts = np.frombuffer(ole.openstream("VGData").read(), dtype="<f8")
        space = ole.openstream("VGSpaceAxes").read()
        start, step = struct.unpack_from("<dd", space, 30)
    expected_be = 1486.6800537109375 - (start + step * np.arange(len(counts)))
    order = np.argsort(expected_be)
    region = vgd.read_vgd_file(path)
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
    with pytest.raises(ValueError, match="数据轴"):
        vgd.read_vgd_file(path)


@pytest.mark.parametrize("offset", [0, 4, 8, 14, 20, 46, 47, 50])
def test_vgd_unknown_space_axis_layout_is_not_guessed(tmp_path, offset):
    path = _modified_vgd(tmp_path, "VGSpaceAxes", lambda data: data.__setitem__(offset, 255))
    with pytest.raises(ValueError, match="空间轴"):
        vgd.read_vgd_file(path)


@pytest.mark.parametrize("value", [0., -1., np.nan, np.inf, -np.inf, True, "unknown"])
def test_vgd_explicit_photon_energy_must_be_finite_positive(value):
    with pytest.raises(ValueError, match="光源能量"):
        vgd.read_vgd_file(VGD, hv=value)


def test_vgd_explicit_photon_energy_preserves_counts_and_records_source():
    original = vgd.read_vgd_file(VGD)
    explicit = vgd.read_vgd_file(VGD, hv=1253.6)
    np.testing.assert_allclose(explicit.be - original.be, 1253.6 - original.meta["hv"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(explicit.counts, original.counts)
    assert explicit.meta["hv_source"] == "explicit"


@pytest.mark.parametrize("value", [0., -1., np.nan, np.inf, -np.inf])
def test_vgd_present_invalid_source_field_cannot_fall_back(tmp_path, value):
    path = _modified_vgd(tmp_path, PROPERTY,
                         lambda data: struct.pack_into("<f", data, _source_slot(data)[1] + 4, value))
    with pytest.raises(ValueError, match="光源能量"):
        vgd.read_vgd_file(path)


def test_vgd_missing_source_field_falls_back_with_warning_and_no_decoy_scan(tmp_path):
    path = _modified_vgd(tmp_path, PROPERTY,
                         lambda data: struct.pack_into("<I", data, _source_slot(data)[0], 999999))
    region = vgd.read_vgd_file(path)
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
    region = vgd.read_vgd_file(path)
    assert region.meta["hv"] == float(np.float32(1253.6))
    assert region.meta["hv_source"] == "vgd-property:105"


def test_vgd_negative_step_keeps_counts_paired(tmp_path):
    path = _modified_vgd(tmp_path, "VGSpaceAxes", lambda data: struct.pack_into("<d", data, 38, -.1))
    with olefile.OleFileIO(str(path)) as ole:
        raw = np.frombuffer(ole.openstream("VGData").read(), dtype="<f8")
    np.testing.assert_array_equal(vgd.read_vgd_file(path).counts, raw)


@pytest.mark.parametrize("offset,kind,value", [(26,"<i",450), (26,"<i",0), (30,"<d",np.nan),
                                               (38,"<d",0.), (38,"<d",np.inf)])
def test_vgd_invalid_axis_values_are_rejected(tmp_path, offset, kind, value):
    path = _modified_vgd(tmp_path, "VGSpaceAxes", lambda data: struct.pack_into(kind, data, offset, value))
    with pytest.raises(ValueError, match="点数|数值异常"):
        vgd.read_vgd_file(path)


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
    with pytest.raises(ValueError, match="属性|光源能量字段"):
        vgd.read_vgd_file(path)


def test_missing_property_stream_is_an_explicit_compatibility_fallback():
    class Missing:
        def exists(self, name):
            return False
    meta = source_metadata(Missing(), None, 1486.6)
    assert meta["hv_source"] == "fallback-al-ka" and meta["import_warnings"]


@pytest.mark.parametrize("payload", [b"", b"\x00" * 48])
def test_truncated_property_header_is_rejected(payload):
    with pytest.raises(ValueError, match="过短"):
        _source_property(payload)


@pytest.mark.parametrize("size", [0, 8, 15, 17])
def test_incomplete_vgd_strength_stream_is_rejected(size):
    with pytest.raises(ValueError, match="数据点不足|长度"):
        vgd._decode_counts(b"\x00" * size)


@pytest.mark.parametrize("size", [0, 23, 32, 40])
def test_multidimensional_or_incomplete_data_axes_are_rejected(size):
    with pytest.raises(ValueError, match="多维|未知"):
        vgd._validate_data_axes(b"\x00" * size, 4)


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
    assert vgd._scan_source_energy(Streams(struct.pack("<ff", 1253.6, 1486.68))) == float(np.float32(1486.68))
    assert vgd._scan_source_energy(Streams(struct.pack("<f", 1253.6))) == float(np.float32(1253.6))
    assert vgd._scan_source_energy(Streams(b"\x00" * 4)) == 1486.6


@pytest.mark.parametrize("address", ["E15", "E16", "B16", "H15", "H16"])
def test_excel_extra_channel_declaration_is_not_ignored_when_channel_is_empty(tmp_path, address):
    with pytest.raises(ValueError, match="表头含额外"):
        read_avantage(_workbook(tmp_path, {address: "Second channel"}))


def test_excel_data_outside_declared_block_and_first_columns_is_not_ignored(tmp_path):
    with pytest.raises(ValueError, match="数据块之后"):
        read_avantage(_workbook(tmp_path, {"H20": 500.}))


def test_vgd_explicit_hv_does_not_bypass_axis_layout_validation(tmp_path):
    path = _modified_vgd(tmp_path, "VGDataAxes", lambda data: struct.pack_into("<i", data, 4, 2))
    with pytest.raises(ValueError, match="数据轴"):
        vgd.read_vgd_file(path, hv=1253.6)


def test_excel_sideways_extra_axis_declaration_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="额外轴声明"):
        read_avantage(_workbook(tmp_path, {"E7": "Axis", "F7": "Etch Time"}))


def test_vgd_source_field_cannot_alias_an_unrelated_property_value(tmp_path):
    def alias(data):
        source_entry, _ = _source_slot(data)
        base = struct.unpack_from("<I", data, 44)[0]
        count = struct.unpack_from("<I", data, base + 4)[0]
        entries = [struct.unpack_from("<II", data, base + 8 + index * 8) for index in range(count)]
        offset = next(offset for key, offset in entries if key == 404)
        struct.pack_into("<I", data, source_entry + 4, offset)
    path = _modified_vgd(tmp_path, PROPERTY, alias)
    with pytest.raises(ValueError, match="重复"):
        vgd.read_vgd_file(path)


def test_vgd_explicit_source_does_not_mask_a_corrupt_present_property_directory(tmp_path):
    path = _modified_vgd(tmp_path, PROPERTY, lambda data: struct.pack_into("<I", data, 44, 12))
    with pytest.raises(ValueError, match="属性目录"):
        vgd.read_vgd_file(path, hv=1253.6)


def test_excel_additional_axis_in_metadata_area_is_still_an_axis_declaration(tmp_path):
    with pytest.raises(ValueError, match="额外轴声明"):
        read_avantage(_workbook(tmp_path, {"H7": "Axis", "I7": "Etch Time"}))
