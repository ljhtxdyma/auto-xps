"""真实输入边界回归：网格、JSON、VAMAS、卷积、NAP 和报告文本。"""
import json
from pathlib import Path

import numpy as np
import openpyxl
import pytest

from autoxps.core.importers import sniff_and_import
from autoxps.core.importers.kfitting import read_kfitting
from autoxps.core.importers.vamas import read_vamas
from autoxps.core.model import XPSRegion
from autoxps.knowledge.library import ReferenceLibrary
from autoxps.report.xlsx import export_integrated_report, export_report
from autoxps.sim.augment import broaden
from autoxps.sim.backends.nap import (
    gas_number_density_nm3, imfp_nm, inelastic_scattering_fraction, loss_curve,
)
from autoxps_vamas.vamas_parser import VamasParser
from contracts import call, raises

DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize("second", [[0., .1, 2.9, 3.], [0., 1., 2.0001, 3.]])
def test_reference_internal_grid_mismatch_is_rejected(second):
    first = call(XPSRegion, "A", [0., 1., 2., 3.], [1., 3., 2., 1.])
    other = call(XPSRegion, "B", second, first.counts)
    raises(ValueError, ReferenceLibrary, {"A": first, "B": other}, match="网格")


def test_reference_common_nonuniform_grid_is_rejected():
    first = call(XPSRegion, "A", [0., .1, 2.9, 3.], [1., 3., 2., 1.])
    raises(ValueError, ReferenceLibrary, {"A": first}, match="等步长")


def test_reference_duplicate_normalized_phase_names_are_rejected():
    region = call(XPSRegion, "A", [0., 1., 2.], [1., 3., 2.])
    raises(ValueError, ReferenceLibrary, {"Co2p CoO": region, "CoO": region}, match="重复")


def test_reference_duplicate_file_labels_are_not_silently_overwritten(tmp_path):
    for name in ("a", "b"):
        (tmp_path / f"{name}.txt").write_text("Co2p CoO\n0 1\n1 3\n2 2\n", encoding="utf-8")
    raises(ValueError, ReferenceLibrary.load, tmp_path, match="重复")


def test_equivalent_floating_point_reference_grids_are_accepted():
    first = call(XPSRegion, "A", np.linspace(770., 840., 701), np.ones(701))
    other = call(XPSRegion, "B", 770. + np.arange(701) * .1, np.ones(701))
    assert call(ReferenceLibrary, {"A": first, "B": other}).matrix().shape == (2, 701)


@pytest.mark.parametrize("data", [[], None, 1, "project", {"Core levels": {"C1s": None}},
                                 {"Core levels": {"C1s": []}},
                                 {"Core levels": {"C1s": {"B.E.": [1, 2]}}},
                                 {"Core levels": {"C1s": {"B.E.": [{}, {}], "Raw Data": [1, 2]}}},
                                 {"Core levels": {"C1s": {"B.E.": 1, "Raw Data": [1, 2]}}}])
def test_kfitting_structure_errors_are_local_and_do_not_hide_valid_csv(tmp_path, data):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "valid.csv").write_text("1,10\n2,20\n", encoding="utf-8")
    raises(ValueError, read_kfitting, bad, match="bad.json")
    loaded = call(sniff_and_import, tmp_path)
    assert len(loaded) == 1 and loaded[0].name == "valid"
    np.testing.assert_array_equal(loaded[0].counts, [10, 20])


def test_kfitting_valid_metadata_and_descending_arrays_are_preserved(tmp_path):
    path = tmp_path / "valid.json"
    path.write_text(json.dumps({"Core levels": {"C1s": {"B.E.": [3., 2., 1.],
                                                        "Raw Data": [10., 30., 20.]}},
                                "SampleNames": {"C1s": "sample-a"}}), encoding="utf-8")
    region = call(read_kfitting, path)[0]
    assert region.meta == {"source": str(path), "sample": "sample-a"}
    np.testing.assert_array_equal(region.be, [1., 2., 3.])
    np.testing.assert_array_equal(region.counts, [20., 30., 10.])


@pytest.mark.parametrize("length,index", [(1, 0), (5, 0), (5, 2), (6, 5), (101, 50)])
def test_broadening_preserves_input_length_and_center_with_large_kernel(length, index):
    counts = np.zeros(length)
    counts[index] = 1.
    actual = call(broaden, counts, .1, 2.)
    assert actual.shape == counts.shape
    # Pad explicitly enough that the unchanged long-spectrum operation is valid.
    extended = call(broaden, np.pad(counts, (100, 100)), .1, 2.)[100:100+length]
    np.testing.assert_allclose(actual, extended, atol=1e-14)
    assert np.argmax(actual) == index
    assert actual.sum() <= 1. + 1e-12  # finite window loses edge tails; no artificial renormalization


def vamas_document(blocks):
    header = ["VAMAS Surface Chemical Analysis Standard Data Transfer Format 1988 May 4",
              "AutoXPS test", "Synthetic", "Synthetic", "Synthetic", 0,
              "NORM", "REGULAR", 1, 0, 0, 0, 0, 0, len(blocks)]
    output = list(header)
    for species, transition, start, step, values, hv, label in blocks:
        output.extend([species+transition, "Synthetic", 2026, 1, 1, 0, 0, 0, 0, 0, "XPS",
                       "Mg K alpha", hv, 0, 0, 0, 0, 180, "FAT", 20, 1, 0, 0,
                       0, 0, 0, 0, species, transition, -1, label, "eV", start, step,
                       1, "Counts", "counts/s", "count rate", 1, 3, 0, 0, 0, 0, 0,
                       len(values), min(values), max(values), *values])
    return "\n".join(str(value) for value in output) + "\n"


def test_vamas_preserves_millielectronvolt_grid_and_source_metadata(tmp_path):
    path = tmp_path / "fine.vms"
    path.write_text(vamas_document([("C", "1s", 100.0002, .001, [1, 3, 2, 1], 1253.6,
                                    "Binding Energy")]), encoding="utf-8")
    region = call(read_vamas, path)[0]
    np.testing.assert_allclose(region.be, [100.0002, 100.0012, 100.0022, 100.0032], rtol=0, atol=1e-12)
    assert region.meta["hv"] == 1253.6
    assert region.meta["original_axis"] == "Binding Energy"
    assert region.meta["counts_unit"] == "counts/s" and region.meta["scans"] == 3


@pytest.mark.parametrize("values,expected", [
    ([-5., -1.25, 0., -2.5], [0., 0., 0., 0.]),    # 全部不大于 0：负基线同样裁到 0
    ([0., 0., 0., 0.], [0., 0., 0., 0.]),          # 没有负值：保持原样
    ([3.5, -1., 0., -2.5], [3.5, 0., 0., 0.]),     # 正负混合：只动负值
    ([.5, -1., 0., -2.5], [.5, 0., 0., 0.]),       # 小于 1 的正值不是基线，照样保留
])
def test_vamas_clips_negative_baseline_whether_or_not_positive_counts_exist(tmp_path, values, expected):
    """负基线噪声一律裁到 0，不依赖谱里有没有正值；小于 1 的正值不是基线，照样保留。"""
    path = tmp_path / "baseline.vms"
    path.write_text(vamas_document([("C", "1s", 284., .1, values, 1486.6, "Binding Energy")]),
                    encoding="utf-8")
    region = call(read_vamas, path)[0]
    np.testing.assert_array_equal(region.counts, expected)


def test_vamas_reused_parser_resets_blocks_and_header_after_each_file(tmp_path):
    parser = call(VamasParser)
    first = parser.parse_file(str(DATA / "bam_jrc620001.vms"))
    old_header = parser.header
    assert len(first) > 1
    path = tmp_path / "single.vms"
    path.write_text(vamas_document([("C", "1s", 280., .1, [1, 3, 1], 1253.6,
                                    "Binding Energy")]), encoding="utf-8")
    second = parser.parse_file(str(path))
    assert len(second) == len(parser.blocks) == 1
    assert parser.header is not old_header
    assert not hasattr(parser.header, "nr_positions")
    third = parser.parse_file(str(path))
    assert len(third) == 1 and third[0]["group_name"] == "Synthetic"


@pytest.mark.parametrize("hv", [np.nan, np.inf, -1.])
def test_vamas_invalid_photon_energy_is_rejected(tmp_path, hv):
    path = tmp_path / "invalid-hv.vms"
    path.write_text(vamas_document([("C", "1s", 280., .1, [1, 3, 1], hv,
                                    "Binding Energy")]), encoding="utf-8")
    raises(ValueError, read_vamas, path, match="光源能量")


@pytest.mark.parametrize("hv", [1e-300, .5, 1253.6])
def test_vamas_any_finite_positive_photon_energy_is_accepted(tmp_path, hv):
    """规则是“有限正数”，没有另设下限：零点以上的正数一律接受（0 本身按缺值回退，见下一例）。"""
    path = tmp_path / "small-hv.vms"
    path.write_text(vamas_document([("C", "1s", 280., .1, [1, 3, 1], hv, "Binding Energy")]),
                    encoding="utf-8")
    assert call(read_vamas, path)[0].meta["hv"] == hv


def test_vamas_missing_energy_ke_fallback_and_binding_axis_preserved():
    from types import SimpleNamespace

    from autoxps.core.importers.vamas import _source_energy, _to_binding_energy

    axis = np.array([100., 101., 102.])
    missing = SimpleNamespace(abscissaLabel="kinetic energy")
    assert call(_source_energy, missing) == 1486.6
    np.testing.assert_allclose(call(_to_binding_energy, axis, missing), 1486.6 - axis)
    assert call(_source_energy, SimpleNamespace(sourceEnergy=0.)) == 1486.6
    np.testing.assert_array_equal(call(_to_binding_energy, axis, SimpleNamespace(abscissaLabel="Binding Energy")), axis)


def test_vamas_does_not_mask_unexpected_programming_errors(monkeypatch):
    def broken(*args):
        raise RuntimeError("parser programming defect")

    monkeypatch.setattr(VamasParser, "parse_file", broken)
    raises(RuntimeError, read_vamas, DATA / "Co_references.vms", match="programming defect")


def test_mg_vamas_source_reaches_auger_identification(tmp_path):
    from autoxps.identify.engine import identify_all
    from autoxps.knowledge.textbook import TextbookKB

    blocks = []
    for species, transition, center in (("Cu", "2p", 932.43), ("Cu", "LM2", 1253.6 - 916.74),
                                         ("O", "1s", 530.0)):
        axis = np.linspace(center-5, center+5, 201)
        values = 10 + 1000*np.exp(-((axis-center)/.5)**2)
        blocks.append((species, transition, axis[0], .05, values, 1253.6, "Binding Energy"))
    path = tmp_path / "mg.vms"
    path.write_text(vamas_document(blocks), encoding="utf-8")
    regions = call(sniff_and_import, path)
    report = call(next, (item for item in call(identify_all, regions, call(TextbookKB.load)) if item.region == "Cu2p"))
    cu2o = call(next, (item for item in report.assignments if item.state == "Cu2O"))
    assert cu2o.alpha_measured == pytest.approx(1849.17, abs=.05)
    assert cu2o.z_alpha < .2


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, 0., -1.])
@pytest.mark.parametrize("parameter", ["pressure", "temperature", "distance", "step", "e_max"])
def test_nap_nonfinite_and_out_of_domain_inputs_are_rejected(parameter, value):
    calls = {"pressure": lambda: gas_number_density_nm3(value),
             "temperature": lambda: gas_number_density_nm3(1., value),
             "distance": lambda: inelastic_scattering_fraction("N2", 1., value),
             "step": lambda: loss_curve("N2", step=value),
             "e_max": lambda: loss_curve("N2", e_max=value)}
    raises(ValueError, calls[parameter])


def test_nap_thin_limit_retains_nonzero_probability():
    distance = 1e-20
    expected = .0315 * call(gas_number_density_nm3, 1.) * distance * 1e6
    probability = call(inelastic_scattering_fraction, "N2", 1., distance)
    assert probability > 0
    assert probability == pytest.approx(expected, rel=1e-14, abs=0)


def test_nap_unrepresentable_results_fail_explicitly():
    raises(ValueError, gas_number_density_nm3, 1e300, 1e-300, match="数密度")
    raises(ValueError, imfp_nm, "He", 1e-310, match="平均自由程")


def test_nap_small_window_preserves_nonzero_gaussian_tails():
    np.testing.assert_array_equal(call(loss_curve, "He", e_max=.001), [1.])


def test_nap_large_finite_pressure_does_not_overflow_intermediate_unit_conversion():
    value = call(gas_number_density_nm3, 1e308, 1.)
    assert np.isfinite(value)
    assert value == pytest.approx(1e308 * (100. * 1e-27 / 1.380649e-23))


@pytest.mark.parametrize("text", ["=1+1", "https://example.invalid/data", "mailto:nobody@example.invalid"])
def test_reports_store_imported_text_literally_without_formula_or_hyperlink(tmp_path, text):
    region = call(XPSRegion, text, [1., 2., 3.], [10., 30., 20.], {"source": text})
    result = {"phases": [text], "fractions": np.array([1.]), "std": np.array([.02]), "refined": None}
    single = call(export_report, tmp_path / "single.xlsx", region, result, None)
    integrated = call(export_integrated_report, tmp_path / "all.xlsx", [(region, result)],
                                         identify_rows=[(text, text, 2., text, .1, text)])
    for path in (single, integrated):
        workbook = openpyxl.load_workbook(path)
        seen = []
        for sheet in workbook:
            for row in sheet:
                for cell in row:
                    assert cell.data_type != "f"
                    assert cell.hyperlink is None
                    if cell.value == text:
                        seen.append(cell)
                        assert cell.data_type == "s"
        assert len(seen) >= 3
        workbook.close()
