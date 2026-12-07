"""导入时保持能量/强度对应及原始精度，坏输入不能静默变成可信谱。"""
from pathlib import Path

import numpy as np
import pytest

from autoxps.core.importers.text import read_two_column
from autoxps.core.importers.vamas import read_vamas
from autoxps_vamas.vamas_parser import VamasParser
from test_input_integrity import vamas_document
from contracts import call, raises


COUNTS = np.array([16777217.125, .123456789123456, 31.987654321987, 7.000000019])


def _vamas_file(tmp_path, label="binding energy", step=.001, unit="eV", columns=1):
    text = vamas_document([("C", "1s", 280.00023456789, step, COUNTS, 1253.6, label)])
    lines = text.splitlines()
    lines[lines.index(label) + 1] = unit
    if columns == 2:
        descriptor = lines.index("Counts") - 1
        lines[descriptor:descriptor + 3] = ["2", "Counts", "counts/s", "Transmission", "none"]
        values = lines.index("count rate") + 8
        other = np.array([.12345678901234, 91.234567891234, .0000000123456789, 42.000000001])
        interleaved = np.column_stack((COUNTS, other)).ravel()
        lines[values:] = [8, min(COUNTS), max(COUNTS), min(other), max(other), *interleaved]
    path = tmp_path / "axis.vms"
    path.write_text("\n".join(str(value) for value in lines) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("label", ["binding energy", "Binding Energy", "BINDING ENERGY", "BE", "B.E."])
@pytest.mark.parametrize("step", [.001, -.001])
@pytest.mark.parametrize("unit", ["eV", "EV", "ev"])
def test_vamas_binding_axis_preserves_asymmetric_pairs_and_float64(tmp_path, label, step, unit):
    path = _vamas_file(tmp_path, label, step, unit)
    region = call(read_vamas, path)[0]
    raw_axis = 280.00023456789 + np.arange(4) * step
    order = np.argsort(raw_axis)
    np.testing.assert_array_equal(region.be, raw_axis[order])
    np.testing.assert_array_equal(region.counts, COUNTS[order])
    assert region.meta == {"origin": "VAMAS", "group": "Synthetic", "hv": 1253.6,
                           "original_axis": label, "counts_unit": "counts/s", "scans": 3}


@pytest.mark.parametrize("label", ["kinetic energy", "Kinetic Energy", "KINETIC ENERGY", "KE", "k.e.",
                                  "  KiNeTiC   EnErGy  "])
@pytest.mark.parametrize("step", [.001, -.001])
def test_vamas_kinetic_axis_converts_once_and_keeps_pairs(tmp_path, label, step):
    region = call(read_vamas, _vamas_file(tmp_path, label, step))[0]
    expected_axis = 1253.6 - (280.00023456789 + np.arange(4) * step)
    order = np.argsort(expected_axis)
    np.testing.assert_array_equal(region.be, expected_axis[order])
    np.testing.assert_array_equal(region.counts, COUNTS[order])


@pytest.mark.parametrize("step", [.001, -.001])
def test_vamas_parser_preserves_every_interleaved_variable_in_acquisition_order(tmp_path, step):
    path = _vamas_file(tmp_path, step=step, columns=2)
    spec = call(VamasParser).parse_file(str(path))[0]
    np.testing.assert_array_equal(spec["data"]["x"], 280.00023456789 + np.arange(4) * step)
    np.testing.assert_array_equal(spec["data"]["y0"], COUNTS)
    np.testing.assert_array_equal(spec["data"]["y1"],
                                  [.12345678901234, 91.234567891234, .0000000123456789, 42.000000001])
    region = call(read_vamas, path)[0]
    expected = COUNTS if step > 0 else COUNTS[::-1]
    np.testing.assert_array_equal(region.counts, expected)


@pytest.mark.parametrize("label", ["", "Energy", "Unknown", "Kineticish", "nonbinding energy", "Time"])
def test_vamas_unknown_axis_is_rejected(tmp_path, label):
    raises(ValueError, read_vamas, _vamas_file(tmp_path, label=label), match="能量轴类型")


@pytest.mark.parametrize("unit", ["", "keV", "meV", "J", "seconds", "unknown"])
def test_vamas_unknown_or_scaled_energy_unit_is_rejected(tmp_path, unit):
    raises(ValueError, read_vamas, _vamas_file(tmp_path, unit=unit), match="能量轴单位")


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-16-be"])
def test_text_supported_encodings_keep_label_precision_comments_and_trailing_tabs(tmp_path, encoding):
    content = "# export\n\nCo2p CoO\r\n3.000000000123\t16777217.125\t\t\r\n# note\n2.000000000123 0.123456789123456\n1.000000000123 7.000000019\n"
    payload = content.encode(encoding)
    if encoding == "utf-16-be":
        payload = b"\xfe\xff" + payload
    path = tmp_path / "spectrum.txt"
    path.write_bytes(payload)
    region = call(read_two_column, path)[0]
    assert region.name == "Co2p CoO"
    np.testing.assert_array_equal(region.be, [1.000000000123, 2.000000000123, 3.000000000123])
    np.testing.assert_array_equal(region.counts, [7.000000019, .123456789123456, 16777217.125])


@pytest.mark.parametrize("bad", [b"\xff\x801 10\n2 20\n", b"1 10\x00\n2 20\n", b"1 10\x1b\n2 20\n",
                                b"1 10\x0b\n2 20\n", b"1 10\x7f\n2 20\n", b"\xff\xfe1\x00 \x001",
                                "1 10\n2 20\n".encode("utf-16-le"), "1 10\n2 20\n".encode("utf-32")])
def test_text_invalid_encoding_and_control_bytes_cannot_be_replaced_or_ignored(tmp_path, bad):
    path = tmp_path / "bad.txt"
    path.write_bytes(bad)
    raises(ValueError, read_two_column, path, match="编码|控制字符")


@pytest.mark.parametrize("bad", ["2", "2 bad", "bad 20", "2 20 extra", "2,20,30", "2,,20", "2,20,", ",2,20",
                                "2;20", "new spectrum", "2 20 # inline comment"])
def test_text_rejects_bad_middle_rows_instead_of_dropping_or_truncating(tmp_path, bad):
    path = tmp_path / "bad.csv"
    path.write_text(f"Co2p CoO\n1 10\n{bad}\n3 30\n", encoding="utf-8")
    raises(ValueError, read_two_column, path, match="第 3 行.*两列数值")


@pytest.mark.parametrize("bad", ["1,", "1", "1 10 100", "1,,10", "axis,,counts", "axis,counts,extra", "axis,", "2;20", "1e bad"])
def test_text_malformed_first_numeric_or_csv_header_is_not_misread_as_label(tmp_path, bad):
    path = tmp_path / "bad.csv"
    path.write_text(f"{bad}\n2 20\n3 30\n", encoding="utf-8")
    raises(ValueError, read_two_column, path, match="第 1 行")


@pytest.mark.parametrize("content", ["label\nheader\n1 10\n2 20\n", "1 10\n2 20\nnext block\n3 30\n4 40\n"])
def test_text_rejects_second_label_or_concatenated_region(tmp_path, content):
    path = tmp_path / "blocks.txt"
    path.write_text(content, encoding="utf-8")
    raises(ValueError, read_two_column, path, match="两列数值")


@pytest.mark.parametrize("header", ["Kinetic Energy (eV),Intensity", "KINETIC ENERGY\tCOUNTS", "KE,Counts", "K.E. (eV) cps",
                                   "Kinetic   Energy (eV),Intensity", "Binding Energy (keV),Intensity", "BE [keV] Counts",
                                   "Energy keV Counts", "Energy (KEV)", "KE",
                                   "Kinetic Energy (eV),Counts / s", "Kinetic Energy (eV),Counts per second",
                                   "BE (keV),I", "KE eV I", "BE keV I", "Kinetic Energy/eV,Counts",
                                   "Binding Energy / keV,Intensity", '"Kinetic Energy (eV)","Intensity"',
                                   "Kinetic Energy (eV) count rate", "# Kinetic Energy (eV),Counts",
                                   "#Kinetic Energy (eV),Counts", "#Binding Energy (keV),Counts",
                                   "# BE (keV),I", "# Energy: keV", "# 能量：keV", "动能（eV）,强度",
                                   "结合能（keV） 强度", "动能 计数率", "Kinetic Energy / eV,Counts / s",
                                   "Binding Energy (keV),Photoelectron counts", "Kinetic Energy (joules),Intensity",
                                   "Kinetic Energy [e-volt],Intensity", "X (keV),Counts"])
def test_text_explicit_kinetic_or_kev_column_header_is_rejected(tmp_path, header):
    path = tmp_path / "kinetic.txt"
    path.write_text(f"{header}\n1 10\n2 20\n", encoding="utf-8")
    raises(ValueError, read_two_column, path, match="结合能 eV")


@pytest.mark.parametrize("header", ["Binding Energy (eV),Intensity", "BE\tCounts", "Kinetic study Co2p", "Co2p Kinetic sample",
                                   "Kinetic Energy sample", "Co2p CoO", "结合能（eV） 强度"])
def test_text_valid_headers_and_spectrum_names_do_not_trigger_kinetic_guess(tmp_path, header):
    path = tmp_path / "binding.txt"
    path.write_text(f"{header}\n1 10\n2 20\n", encoding="utf-8")
    region = call(read_two_column, path)[0]
    assert region.name == header.replace(",", " ")
    np.testing.assert_array_equal(region.be, [1, 2])
    np.testing.assert_array_equal(region.counts, [10, 20])


@pytest.mark.parametrize("directory", ["references", "references-cu2p", "references-fe2p"])
def test_all_distributed_reference_texts_remain_compatible(directory):
    paths = sorted((Path(__file__).parents[1] / "data" / directory).glob("*.txt"))
    assert paths
    for path in paths:
        region = call(read_two_column, path)[0]
        assert region.n_points > 2
        assert np.all(np.diff(region.be) > 0)
        assert np.all(np.isfinite(region.counts))


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
def test_vamas_nonfinite_intensity_is_not_converted_into_zero_baseline(tmp_path, bad):
    path = _vamas_file(tmp_path)
    text = path.read_text(encoding="utf-8").replace(str(COUNTS[1]), bad)
    path.write_text(text, encoding="utf-8")
    raises(ValueError, read_vamas, path, match="VAMAS")


def test_text_binding_axis_comment_preserves_filename_region_name(tmp_path):
    path = tmp_path / "C1s.txt"
    path.write_text("# Binding Energy (eV),Photoelectron counts\n1 10\n# acquisition note\n2 20\n", encoding="utf-8")
    region = call(read_two_column, path)[0]
    assert region.name == "C1s"
    np.testing.assert_array_equal(region.counts, [10, 20])


@pytest.mark.parametrize("columns", [1, 2])
@pytest.mark.parametrize("ending", ["", "\n", "\nend of experiment", "\nend of experiment\n\n"])
def test_vamas_final_line_and_legal_terminator_do_not_lose_any_value(tmp_path, columns, ending):
    path = _vamas_file(tmp_path, columns=columns)
    text = path.read_text(encoding="utf-8").rstrip("\n") + ending
    path.write_text(text, encoding="utf-8")
    region = call(read_vamas, path)[0]
    np.testing.assert_array_equal(region.counts, COUNTS)
    data = call(VamasParser).parse_file(str(path))[0]["data"]
    assert len(data[f"y{columns - 1}"]) == 4


@pytest.mark.parametrize("columns", [1, 2])
def test_vamas_truncated_secondary_or_primary_values_are_rejected(tmp_path, columns):
    path = _vamas_file(tmp_path, columns=columns)
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    raises(ValueError, read_vamas, path, match="VAMAS")


@pytest.mark.parametrize("kind, reason", [
    ("magic", "Invalid VAMAS format identifier"),
    ("irregular", "Only REGULAR VAMAS axes are supported"),
    ("unsupported-mode", "Only NORM and MAP VAMAS modes are supported"),
    ("extra-data", "Undeclared data after the final VAMAS block"),
    ("after-terminator", "Undeclared data after the final VAMAS block"),
    ("nondivisible", "VAMAS ordinate count must be divisible by the variable count"),
])
def test_vamas_unsupported_or_inconsistent_structure_is_rejected_with_its_reason(tmp_path, kind, reason):
    """拒绝的文件报出解析器给出的原因（用户由此知道差在哪里），不只是“格式不符”。"""
    path = _vamas_file(tmp_path, columns=2)
    lines = path.read_text(encoding="utf-8").splitlines()
    changes = {"magic": (0, "NOT VAMAS"), "irregular": (7, "IRREGULAR"),
               "unsupported-mode": (6, "MAPDP"), "nondivisible": (lines.index("count rate") + 8, "7")}
    if kind in changes:
        index, value = changes[kind]
        lines[index] = value
    else:
        lines.extend(["end of experiment"] if kind == "after-terminator" else [])
        lines.extend(["UNDECLARED SECOND SPECTRUM", "530", "123"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    error = raises(ValueError, read_vamas, path)
    assert f"{path.name} 无法解析为 VAMAS 文件（格式不符：{reason}）" == str(error)


@pytest.mark.parametrize(("kind", "reason"), [
    ("binary", "不是 UTF-8 文本"), ("latin-1", "不是 UTF-8 文本"),
    ("empty", "文件提前结束或缺少数据块"), ("magic-only", "文件提前结束或缺少数据块"),
    ("cut-in-header", "文件提前结束或缺少数据块"), ("truncated", "数据块中途结束"),
    ("not-a-number", "某一行的内容不是规定的数值"), ("not-a-float", "某一行的内容不是规定的数值"),
])
def test_vamas_files_broken_before_the_parser_can_say_why_are_explained_in_plain_words(tmp_path, kind, reason):
    """解析器没来得及给出原因、只剩 Python 报错时（编码、越界、数值转换），用户仍然看得到差在哪里。"""
    path = _vamas_file(tmp_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    if kind == "binary":
        path.write_bytes(bytes(range(256)) * 40)
    elif kind == "latin-1":
        path.write_bytes(path.read_bytes() + "café\n".encode("latin-1"))
    elif kind == "empty":
        path.write_bytes(b"")
    elif kind == "magic-only":
        path.write_text(lines[0] + "\n", encoding="utf-8")
    elif kind == "cut-in-header":
        path.write_text("\n".join(lines[:len(lines) // 2]) + "\n", encoding="utf-8")
    elif kind == "truncated":
        path.write_text("\n".join(lines[:-2]) + "\n", encoding="utf-8")  # 少于声明的数值行数
    elif kind == "not-a-float":
        lines[lines.index("eV") + 1] = "abcd"  # 能量起点应为小数
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        lines[lines.index("2026")] = "abcd"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    raises(ValueError, read_vamas, path, match=reason)


def test_vamas_missing_block_field_is_named_in_the_rejection(tmp_path, monkeypatch):
    """解析器因缺少数据块字段报 KeyError 时，拒绝原因写出字段名，而不是只剩一对引号。"""
    from autoxps.core.importers import vamas

    class _Parser:
        def parse_file(self, path):
            raise KeyError("experiment_type")

    monkeypatch.setattr(vamas, "VamasParser", _Parser)
    raises(ValueError, read_vamas, tmp_path / "missing.vms", match="缺少规范要求的数据块字段：'experiment_type'")


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
def test_vamas_nonfinite_secondary_variable_cannot_be_silently_discarded(tmp_path, bad):
    path = _vamas_file(tmp_path, columns=2)
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[-1] = bad
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    raises(ValueError, read_vamas, path, match="VAMAS")


@pytest.mark.parametrize("marker", ["# Region: O1s", "# Region O1s", "# Spectrum: second", "# 区域：O1s", "# O1s", "# Cu2p3/2",
                                      "#Region: O1s", "#Cu2p3/2"])
def test_text_comment_region_declaration_cannot_merge_a_second_region(tmp_path, marker):
    path = tmp_path / "regions.txt"
    path.write_text(f"# Region: C1s\n280 10\n281 20\n{marker}\n530 300\n531 100\n", encoding="utf-8")
    raises(ValueError, read_two_column, path, match="第二个谱区")


def test_vamas_casa_repeated_cr_lines_remain_compatible(tmp_path):
    path = _vamas_file(tmp_path)
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\r\n"))
    region = call(read_vamas, path)[0]
    np.testing.assert_array_equal(region.counts, COUNTS)
