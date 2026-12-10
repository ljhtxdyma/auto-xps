"""真实 VAMAS MAP 导入的精确坐标身份，不通过模拟解析器绕过文件格式。"""
import json
from operator import getitem
from pathlib import Path

import pytest

from autoxps.core.context import bind_source, sample_key, source_sample_key
from autoxps.core.importers import sniff_and_import
from autoxps.core.importers.vamas import _canonical_coordinate, read_vamas
from contracts import call, raises


def _document(blocks, mode="MAP"):
    """生成包含真实 MAP/NORM 头、块和强度值的最小 VAMAS 文本。"""
    header = ["VAMAS Surface Chemical Analysis Standard Data Transfer Format 1988 May 4",
              "AutoXPS identity test", "Synthetic", "Synthetic", "Synthetic", 0,
              mode, "REGULAR", 1]
    if mode == "MAP":
        header.extend([len(blocks), len(blocks), len(blocks)])
    header.extend([1, "Etch Time", "s", 0, 0, 0, 0, len(blocks)])
    output = list(header)
    for species, transition, sample, x, y in blocks:
        output.extend([species+transition, sample, 2026, 1, 1, 0, 0, 0, 0, 0, "XPS"])
        if mode == "MAP":
            output.extend([x, y])
        output.extend([0, "Al K alpha", 1486.6, 0, 0, 0])
        if mode == "MAP":
            output.extend([0, 0])
        output.extend([0, 180, "FAT", 20, 1, 0, 0, 0, 0, 0, 0,
                       species, transition, -1, "Binding Energy", "eV", 280., .1,
                       1, "Counts", "counts/s", "count rate", 1, 3, 0, 0, 0, 0, 0,
                       3, 1, 3, 1, 3, 2])
    return "\n".join(str(value) for value in output) + "\n"


def _write(path, blocks, mode="MAP"):
    path.write_text(_document(blocks, mode), encoding="utf-8")
    return path


def test_map_equivalent_coordinates_share_identity_across_orbitals(tmp_path):
    path = _write(tmp_path / "map.vms", [("C", "1s", "sample A", "1", "-0"),
                                        ("O", "1s", "sample A", "1.0", "+0.000e999")])
    packed = call(read_vamas, path)
    first, second = call(getitem, packed, 0), call(getitem, packed, 1)
    assert first.name == "C1s" and second.name == "O1s"
    assert call(sample_key, first) == call(sample_key, second)
    assert call(sample_key, first) == call(source_sample_key, path, "vamas-map", "sample A", "1e0", "0")
    for region, x, y in [(first, "1", "-0"), (second, "1.0", "+0.000e999")]:
        assert call(getitem, region.meta, "vamas_mode") == "MAP"
        assert call(getitem, region.meta, "vamas_sample_id") == "sample A"
        assert call(getitem, region.meta, "map_x") == x
        assert call(getitem, region.meta, "map_y") == y
        assert call(getitem, region.meta, "group") == "sample A"
        identity = call(sample_key, region)
        assert call(sample_key, call(bind_source, region, path)) == identity


def test_map_distinct_coordinates_samples_and_sources_are_isolated(tmp_path):
    blocks = [("C", "1s", "sample A", "1", "2"),
              ("O", "1s", "sample A", "2", "2"),
              ("N", "1s", "sample A", "1", "3"),
              ("C", "1s", "sample B", "1", "2")]
    first = call(read_vamas, _write(tmp_path / "first.vms", blocks))
    second = call(read_vamas, _write(tmp_path / "second.vms", blocks))
    assert len({call(sample_key, region) for region in first + second}) == 8


def test_map_more_than_28_significant_digits_remain_distinct(tmp_path):
    x1 = "1.1234567890123456789012345678901"
    x2 = "1.1234567890123456789012345678902"
    path = _write(tmp_path / "precise.vms", [("C", "1s", "A", x1, "2"),
                                            ("O", "1s", "A", x2, "2"),
                                            ("N", "1s", "A", x1+"000", "2")])
    packed = call(read_vamas, path)
    first, second, equivalent = call(getitem, packed, 0), call(getitem, packed, 1), call(getitem, packed, 2)
    assert call(sample_key, first) != call(sample_key, second)
    assert call(sample_key, first) == call(sample_key, equivalent)
    assert call(getitem, first.meta, "map_x") == x1


@pytest.mark.parametrize("x1,x2", [("1e999999999", "10e999999998"),
                                  ("-1e-999999999", "-0.1e-999999998")])
def test_map_extreme_exponents_are_compact_and_exact(tmp_path, x1, x2):
    path = _write(tmp_path / "exponent.vms", [("C", "1s", "A", x1, "0"),
                                             ("O", "1s", "A", x2, "0")])
    packed = call(read_vamas, path)
    first, equivalent = call(getitem, packed, 0), call(getitem, packed, 1)
    assert call(sample_key, first) == call(sample_key, equivalent)
    coordinates = json.loads(call(sample_key, first).removeprefix("sample:"))[-2:]
    assert len(coordinates[0]) < 20
    assert call(getitem, first.meta, "map_x") == x1


@pytest.mark.parametrize("invalid", ["NaN", "sNaN", "Infinity", "-Inf", "", "missing"])
@pytest.mark.parametrize("axis", ["x", "y"])
def test_map_invalid_or_missing_coordinate_cannot_fall_back_to_group(tmp_path, invalid, axis):
    x, y = (invalid, "1") if axis == "x" else ("1", invalid)
    path = _write(tmp_path / "invalid.vms", [("C", "1s", "shared group", x, y)])
    raises(ValueError, read_vamas, path, match=rf"invalid.vms.*MAP {axis} 坐标")


@pytest.mark.parametrize("invalid", [None, 1, 1.0, b"1", True, ["1"]])
def test_map_coordinate_requires_original_text_without_prior_numeric_conversion(invalid):
    raises(ValueError, _canonical_coordinate, invalid, "x", Path("map.vms"), match="MAP x 坐标必须为原始文本")


def test_norm_import_keeps_legacy_metadata_and_group_identity(tmp_path):
    path = _write(tmp_path / "normal.vms", [("C", "1s", "A", "", ""),
                                           ("O", "1s", "A", "", ""),
                                           ("N", "1s", "B", "", "")], mode="NORM")
    packed = call(read_vamas, path)
    first, second, other = call(getitem, packed, 0), call(getitem, packed, 1), call(getitem, packed, 2)
    assert first.meta == {"origin": "VAMAS", "group": "A", "hv": 1486.6,
                          "original_axis": "Binding Energy", "counts_unit": "counts/s", "scans": 3}
    imported = call(sniff_and_import, path)
    assert call(sample_key, imported[0]) == call(sample_key, imported[1])
    assert call(sample_key, imported[0]) != call(sample_key, imported[2])
    assert call(getitem, second.meta, "group") == "A"
    assert call(getitem, other.meta, "group") == "B"


def test_existing_real_map_fixture_imports_with_position_identity():
    regions = call(read_vamas, Path(__file__).parent / "data" / "bam_jrc620001.vms")
    assert len(regions) == 13
    for region in regions:
        assert call(getitem, region.meta, "vamas_mode") == "MAP"
        assert call(getitem, region.meta, "map_x") and call(getitem, region.meta, "map_y")
