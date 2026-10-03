"""XPSRegion 数据模型测试。"""
import numpy as np
import pytest

from autoxps.core.model import XPSRegion, Sample


def test_region_basic_construction():
    be = np.array([780.0, 780.1, 780.2])
    counts = np.array([100.0, 200.0, 150.0])
    r = XPSRegion(name="Co2p", be=be, counts=counts)
    assert r.name == "Co2p"
    assert len(r.be) == 3
    assert r.meta == {}


def test_region_normalizes_be_to_ascending():
    be_desc = np.array([782.0, 781.9, 781.8])
    counts = np.array([1.0, 2.0, 3.0])
    r = XPSRegion(name="x", be=be_desc, counts=counts)
    assert list(r.be) == [781.8, 781.9, 782.0]
    assert list(r.counts) == [3.0, 2.0, 1.0]


def test_region_rejects_length_mismatch():
    with pytest.raises(ValueError, match="长度"):
        XPSRegion(name="x", be=np.array([1.0, 2.0]), counts=np.array([1.0]))


def test_region_rejects_nonfinite():
    with pytest.raises(ValueError, match="有限"):
        XPSRegion(name="x", be=np.array([1.0, np.nan]), counts=np.array([1.0, 2.0]))


def test_region_rejects_negative_counts():
    with pytest.raises(ValueError, match="负"):
        XPSRegion(name="x", be=np.array([1.0, 2.0]), counts=np.array([1.0, -2.0]))


def test_region_rejects_non_monotonic_be():
    with pytest.raises(ValueError, match="单调"):
        XPSRegion(
            name="x",
            be=np.array([1.0, 3.0, 2.0]),
            counts=np.array([1.0, 2.0, 3.0]),
        )


def test_region_min_two_points():
    with pytest.raises(ValueError, match="2"):
        XPSRegion(name="x", be=np.array([1.0]), counts=np.array([1.0]))


def test_region_rejects_2d_arrays():
    with pytest.raises(ValueError, match="一维"):
        XPSRegion(
            name="x",
            be=np.array([[1.0, 2.0], [3.0, 4.0]]),
            counts=np.array([[1.0, 2.0], [3.0, 4.0]]),
        )


def test_region_rejects_asymmetric_2d():
    """仅一侧为 2D 也必须拒绝（杀死 or→and 变异）。"""
    with pytest.raises(ValueError, match="一维"):
        XPSRegion(
            name="x",
            be=np.array([[1.0, 2.0], [3.0, 4.0]]),
            counts=np.array([1.0, 2.0, 3.0, 4.0]),
        )


def test_resample_onto_interpolates_and_pads_zero():
    r = XPSRegion(name="x", be=np.array([1.0, 2.0, 3.0]), counts=np.array([10.0, 20.0, 30.0]))
    out = r.resample_onto(np.array([0.0, 1.5, 2.5, 4.0]))
    assert list(out.be) == [0.0, 1.5, 2.5, 4.0]
    assert list(out.counts) == pytest.approx([0.0, 15.0, 25.0, 0.0])
    assert out.name == "x"


def test_sample_holds_regions():
    r1 = XPSRegion(name="Co2p", be=np.array([780.0, 780.1]), counts=np.array([1.0, 2.0]))
    s = Sample(name="CoOx", regions=[r1])
    assert s.region_names == ["Co2p"]
    assert s.get("Co2p") is r1
    assert s.get("missing") is None
