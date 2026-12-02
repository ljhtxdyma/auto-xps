"""XPSRegion 数据模型测试。"""
import numpy as np
import pytest

from autoxps.core.model import XPSRegion, Sample
from contracts import call, raises


def test_region_basic_construction():
    be = np.array([780.0, 780.1, 780.2])
    counts = np.array([100.0, 200.0, 150.0])
    r = call(XPSRegion, name="Co2p", be=be, counts=counts)
    assert r.name == "Co2p"
    assert len(r.be) == 3
    assert r.meta == {}


def test_region_normalizes_be_to_ascending():
    be_desc = np.array([782.0, 781.9, 781.8])
    counts = np.array([1.0, 2.0, 3.0])
    r = call(XPSRegion, name="x", be=be_desc, counts=counts)
    assert list(r.be) == [781.8, 781.9, 782.0]
    assert list(r.counts) == [3.0, 2.0, 1.0]


def test_region_rejects_length_mismatch():
    raises(ValueError, XPSRegion, name="x", be=np.array([1.0, 2.0]), counts=np.array([1.0]), match="长度")


def test_region_rejects_nonfinite():
    raises(ValueError, XPSRegion, name="x", be=np.array([1.0, np.nan]), counts=np.array([1.0, 2.0]), match="有限")


def test_region_rejects_negative_counts():
    raises(ValueError, XPSRegion, name="x", be=np.array([1.0, 2.0]), counts=np.array([1.0, -2.0]), match="负")


def test_region_rejects_non_monotonic_be():
    raises(ValueError, XPSRegion, name="x", be=np.array([1.0, 3.0, 2.0]), counts=np.array([1.0, 2.0, 3.0]), match="单调")


def test_region_min_two_points():
    raises(ValueError, XPSRegion, name="x", be=np.array([1.0]), counts=np.array([1.0]), match="2")


def test_region_rejects_2d_arrays():
    raises(ValueError, XPSRegion,
           name="x", be=np.array([[1.0, 2.0], [3.0, 4.0]]), counts=np.array([[1.0, 2.0], [3.0, 4.0]]),
           match="一维")


def test_region_rejects_asymmetric_2d():
    """仅一侧为 2D 也必须拒绝（杀死 or→and 变异）。"""
    raises(ValueError, XPSRegion,
           name="x", be=np.array([[1.0, 2.0], [3.0, 4.0]]), counts=np.array([1.0, 2.0, 3.0, 4.0]),
           match="一维")


def test_resample_onto_interpolates_and_pads_zero():
    r = call(XPSRegion, name="x", be=np.array([1.0, 2.0, 3.0]), counts=np.array([10.0, 20.0, 30.0]))
    out = r.resample_onto(np.array([0.0, 1.5, 2.5, 4.0]))
    assert list(out.be) == [0.0, 1.5, 2.5, 4.0]
    assert list(out.counts) == pytest.approx([0.0, 15.0, 25.0, 0.0])
    assert out.name == "x"


def test_sample_holds_regions():
    r1 = call(XPSRegion, name="Co2p", be=np.array([780.0, 780.1]), counts=np.array([1.0, 2.0]))
    s = call(Sample, name="CoOx", regions=[r1])
    assert s.region_names == ["Co2p"]
    assert s.get("Co2p") is r1
    assert s.get("missing") is None
