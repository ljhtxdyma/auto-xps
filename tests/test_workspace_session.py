"""Portable workspace snapshots retain identities and reject corrupt state."""
from __future__ import annotations

import copy
import json
from dataclasses import fields
from operator import getitem, setitem
from pathlib import Path

import numpy as np
import pytest

from autoxps.core.model import XPSRegion
from autoxps.core.session import (
    normalize_state, read_session, read_workspace, save_session, save_workspace,
)
from autoxps.fit.refine import RefineResult
from contracts import call, raises


@pytest.fixture
def workspace(tmp_path):
    sources = [str(tmp_path / folder / "same.csv") for folder in ("sample-a", "sample-b")]
    grid = np.array([930.0, 932.0, 934.0, 936.0])
    regions = [call(XPSRegion, "Cu2p", grid.copy(), np.array([10., 20., 50., 12.]) + i,
                         {"source": source, "extra": {"values": [1, "中文", True, None, 1.2]}})
               for i, source in enumerate(sources)]
    result = {
        "phases": ["Cu metal", "CuO"], "fractions": np.array([.6, .4], np.float32),
        "std": np.array([.02, .03]), "grid": grid.copy(), "spectrum": np.array([.2, .4, 1., .24]),
        "refined": call(RefineResult,
            phases=["CuO", "Cu metal"], fractions=np.array([.3, .7]),
            shift_eV=-.23, sigma_eV=.4, r_squared=.987, grid=grid.copy(),
            model_curve=np.array([.22, .38, .98, .25]), normalization_peak=47.5,
            phase_curves=[("Cu metal", np.array([.1, .2, .7, .15])),
                          ("CuO", np.array([.1, .15, .25, .08]))],
        ),
    }
    other = {"phases": ["Cu metal", "CuO"], "fractions": np.array([.1, .9]),
             "std": np.array([.04, .05]), "refined": None}
    analyses = {id(regions[0]): result, id(regions[1]): other}
    state = call(normalize_state, {}, regions)
    state.update(current_tab="identify", current_region=1, overlay_indices=[1, 0],
                 view_range=[[931., 935.], [5., 60.]],
                 identify_rows=[("sample-a · Cu2p", "Cu", 932.5, "CuO", .25, "通过")])
    state["calibrations"] = {state["sample_keys"][0]: 0., state["sample_keys"][1]: -.75}
    state["view_flags"].update(smooth=True, normalize=True, raw=False)
    return regions, analyses, sources, state


@pytest.fixture
def snapshot(tmp_path, workspace):
    path = tmp_path / "完整会话.axp.json"
    call(save_workspace, path, *workspace)
    return path, json.loads(path.read_text(encoding="utf-8"))


def assert_refined_equal(actual, expected):
    assert isinstance(actual, RefineResult)
    for field in fields(RefineResult):
        left, right = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(right, np.ndarray):
            np.testing.assert_array_equal(left, right)
        elif field.name == "phase_curves":
            assert [name for name, _ in left] == [name for name, _ in right]
            for (_, first), (_, second) in zip(left, right, strict=True):
                np.testing.assert_array_equal(first, second)
        else:
            assert left == right


def test_complete_roundtrip_keeps_duplicate_names_separate(snapshot, workspace):
    path, payload = snapshot
    regions, analyses, sources, state = workspace
    assert payload["version"] == 2
    assert set(payload) == {"format", "version", "regions", "analyses", "sources", "state"}
    assert all(not Path(source).exists() for source in sources)
    loaded = call(read_workspace, path)
    assert loaded["legacy"] is False
    assert loaded["sources"] == sources == call(read_session, path)
    assert loaded["state"] == json.loads(json.dumps(state))
    assert set(loaded["analyses"]) == {id(region) for region in loaded["regions"]}
    assert not set(loaded["analyses"]) & set(analyses)
    for original, restored in zip(regions, loaded["regions"], strict=True):
        assert restored is not original and restored.name == original.name
        assert restored.meta == original.meta
        np.testing.assert_array_equal(restored.be, original.be)
        np.testing.assert_array_equal(restored.counts, original.counts)
        actual, expected = loaded["analyses"][id(restored)], analyses[id(original)]
        assert actual["phases"] == expected["phases"]
        np.testing.assert_array_equal(actual["fractions"], expected["fractions"])
        np.testing.assert_array_equal(actual["std"], expected["std"])
    first = loaded["analyses"][id(loaded["regions"][0])]
    assert_refined_equal(first["refined"], analyses[id(regions[0])]["refined"])
    np.testing.assert_array_equal(first["grid"], analyses[id(regions[0])]["grid"])
    np.testing.assert_array_equal(first["spectrum"], analyses[id(regions[0])]["spectrum"])
    assert loaded["analyses"][id(loaded["regions"][1])]["refined"] is None
    # Restore owns its arrays and metadata; edits do not mutate the original workspace.
    loaded["regions"][0].counts[0] = 999
    loaded["regions"][0].meta["extra"]["values"].append("new")
    assert regions[0].counts[0] == 10 and len(regions[0].meta["extra"]["values"]) == 5


@pytest.mark.parametrize("tab", [0, 1, "log", "identify"])
def test_default_state_and_tab_restoration(tmp_path, workspace, tab):
    regions, _, _, _ = workspace
    path = tmp_path / "defaults.json"
    call(save_workspace, path, regions, {}, [], {"current_tab": tab, "current_region": 1})
    state = call(read_workspace, path)["state"]
    assert state["current_tab"] == tab and state["current_region"] == 1
    assert state["calibrations"] == {}  # Missing means auto; no synthetic manual zero.
    assert state["overlay_indices"] == [] and state["view_range"] is None
    assert state["view_flags"]["raw"] and not state["view_flags"]["normalize"]


def test_optional_refined_fields_preserve_none(tmp_path, workspace):
    regions, analyses, sources, state = workspace
    refined = analyses[id(regions[0])]["refined"]
    refined.phase_curves = None
    refined.normalization_peak = None
    path = tmp_path / "optional.json"
    call(save_workspace, path, regions, analyses, sources, state)
    loaded = call(read_workspace, path)
    result = loaded["analyses"][id(loaded["regions"][0])]["refined"]
    assert result.phase_curves is None and result.normalization_peak is None


@pytest.mark.parametrize("refined", [False, True])
@pytest.mark.parametrize("delta,valid", [(5e-7, True), (2e-6, False)])
def test_fraction_sum_tolerance_is_one_part_per_million(tmp_path, workspace, refined, delta, valid):
    regions, analyses, sources, state = workspace
    result = analyses[id(regions[0])]
    fractions = np.array([.6, .4 + delta])
    if refined:
        result["refined"].fractions = fractions
    else:
        result["fractions"] = fractions
    path = tmp_path / "tolerance.json"
    if valid:
        call(save_workspace, path, regions, analyses, sources, state)
        assert call(read_workspace, path)["legacy"] is False
    else:
        raises(ValueError, save_workspace, path, regions, analyses, sources, state, match="之和")


@pytest.mark.parametrize("refined", [False, True])
@pytest.mark.parametrize("fractions", [[1.5, 0.], [1 + 5e-7, 0.]])
def test_fraction_above_one_is_rejected_in_its_own_right(tmp_path, workspace, refined, fractions):
    """“相分数不能大于 1”独立于“之和为 1”：明显大于 1 时报的是这一条，不是和不对；
    只超出容差量级时同样拒绝，不因为之和仍在容差内而放行。"""
    regions, analyses, sources, state = workspace
    result = analyses[id(regions[0])]
    if refined:
        result["refined"].fractions = np.array(fractions)
    else:
        result["fractions"] = np.array(fractions)
    raises(ValueError, save_workspace, tmp_path / "above-one.json", regions, analyses, sources, state,
           match="不能大于1")


@pytest.mark.parametrize("version", [None, 1])
def test_legacy_signal_and_old_source_api(tmp_path, version):
    path = tmp_path / "old.json"
    call(save_session, path, ["旧源.csv"])
    if version is not None:
        data = json.loads(path.read_text(encoding="utf-8"))
        data["version"] = version
        path.write_text(json.dumps(data), encoding="utf-8")
    assert call(read_workspace, path) == {"legacy": True, "sources": ["旧源.csv"]}
    assert call(read_session, path) == ["旧源.csv"]


@pytest.mark.parametrize("sources", [[{}], [None], [1], "x.csv", None])
def test_legacy_sources_are_not_coerced(tmp_path, sources):
    path = tmp_path / "bad-source.json"
    path.write_text(json.dumps({"format": "autoxps-session", "sources": sources}), encoding="utf-8")
    raises(ValueError, read_workspace, path)
    raises(ValueError, save_session, path, sources)


@pytest.mark.parametrize("version", [True, False, 0, 3, "2", 2.0, None, [], {}])
def test_unknown_or_invalid_version_fails(snapshot, version):
    path, data = snapshot
    data["version"] = version
    path.write_text(json.dumps(data), encoding="utf-8")
    raises(ValueError, read_workspace, path, match="版本")


def replace_at(data, path, value):
    """把 data 里 path 指向的位置换成 value。位置不存在（被测代码没有保存这一项）是契约失败，
    不是测试代码里的异常。"""
    current = data
    for part in path[:-1]:
        current = call(getitem, current, part)
    call(setitem, current, path[-1], value)


@pytest.mark.parametrize("location,value", [
    (("regions",), []),
    (("regions", 0, "name"), None),
    (("regions", 0, "counts"), [1, 2]),
    (("regions", 0, "counts"), [-1, 2, 3, 4]),
    (("regions", 0, "counts"), [True, 2, 3, 4]),
    (("regions", 0, "counts"), ["1", 2, 3, 4]),
    (("regions", 0, "counts"), [[1, 2, 3, 4]]),
    (("regions", 0, "be"), [936, 934, 932, 930]),
    (("regions", 0, "be"), [930, 930, 934, 936]),
    (("regions", 0, "be"), [930]),
    (("regions", 0, "meta"), []),
    (("analyses", 0, "region_index"), 2),
    (("analyses", 0, "region_index"), -1),
    (("analyses", 0, "region_index"), True),
    (("analyses", 0, "result", "phases"), ["CuO", "CuO"]),
    (("analyses", 0, "result", "phases"), []),
    (("analyses", 0, "result", "fractions"), [.2, .3]),
    (("analyses", 0, "result", "fractions"), [1.1, -.1]),
    (("analyses", 0, "result", "std"), [-.1, .2]),
    (("analyses", 0, "result", "std"), [.1]),
    (("analyses", 0, "result", "grid"), [930, 932]),
    (("analyses", 0, "result", "spectrum"), [1, 2]),
    (("analyses", 0, "result", "refined", "phases"), ["Unknown", "Cu metal"]),
    (("analyses", 0, "result", "refined", "fractions"), [.5, .6]),
    (("analyses", 0, "result", "refined", "sigma_eV"), -.1),
    (("analyses", 0, "result", "refined", "r_squared"), 1.1),
    (("analyses", 0, "result", "refined", "normalization_peak"), 0),
    (("analyses", 0, "result", "refined", "model_curve"), [1, 2]),
    (("analyses", 0, "result", "refined", "phase_curves"), []),
    (("analyses", 0, "result", "refined", "phase_curves", 0), ["CuO"]),
    (("analyses", 0, "result", "refined", "phase_curves", 0, 0), "CuO"),
    (("state", "sample_keys"), ["wrong", "wrong"]),
    (("state", "calibrations"), {"unknown": .2}),
    (("state", "current_tab"), "unknown"),
    (("state", "current_region"), -1),
    (("state", "view_flags", "raw"), 1),
    (("state", "view_flags"), {"unexpected": True}),
    (("state", "overlay_indices"), [0, 0]),
    (("state", "overlay_indices"), [2]),
    (("state", "view_range"), [[2, 1], [0, 1]]),
    (("state", "view_range"), [[1, 1], [0, 1]]),
    (("state", "view_range"), [[1, 2]]),
    (("state", "identify_rows"), [[1, 2]]),
    (("state", "identify_rows"), [[{}, "", "", "", "", ""]]),
])
def test_corrupt_payload_fails_before_objects_are_returned(snapshot, location, value):
    path, data = snapshot
    replace_at(data, location, value)
    path.write_text(json.dumps(data), encoding="utf-8")
    raises(ValueError, read_workspace, path)


@pytest.mark.parametrize("location", [
    ("regions", 0, "counts", 0), ("regions", 0, "be", 0),
    ("regions", 0, "meta", "extra", "values", 0),
    ("analyses", 0, "result", "std", 0),
    ("analyses", 0, "result", "refined", "shift_eV"),
    ("state", "view_range", 0, 0), ("state", "identify_rows", 0, 2),
])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_json_anywhere_is_rejected(snapshot, location, value):
    path, data = snapshot
    replace_at(data, location, value)
    path.write_text(json.dumps(data), encoding="utf-8")
    raises(ValueError, read_workspace, path)


@pytest.mark.parametrize("kind", ["duplicate-analysis", "missing-field", "unpaired-cnn", "extra-field"])
def test_duplicate_missing_and_unknown_fields_fail(snapshot, kind):
    path, data = snapshot
    if kind == "duplicate-analysis":
        data["analyses"].append(copy.deepcopy(data["analyses"][0]))
    elif kind == "missing-field":
        del data["regions"][0]["counts"]
    elif kind == "unpaired-cnn":
        del data["analyses"][0]["result"]["grid"]
    else:
        data["regions"][0]["unexpected"] = "never silently discard"
    path.write_text(json.dumps(data), encoding="utf-8")
    raises(ValueError, read_workspace, path)


@pytest.mark.parametrize("content", [b"\xff", b"{", b"[]", b'{"format":"autoxps-session","sources":[],"sources":[]}'])
def test_unreadable_invalid_or_duplicate_json(tmp_path, content):
    path = tmp_path / "broken.json"
    path.write_bytes(content)
    raises(ValueError, read_workspace, path, match="会话")


def test_missing_file_is_user_facing_value_error(tmp_path):
    raises(ValueError, read_workspace, tmp_path / "missing.json", match="会话")


def test_atomic_replace_failure_preserves_previous_file(snapshot, workspace, monkeypatch):
    import autoxps.core.session as session

    path, _ = snapshot
    before = path.read_bytes()

    def denied(source, target):
        assert target == path
        assert source.parent == path.parent and source != target
        assert json.loads(source.read_text(encoding="utf-8"))["version"] == 2
        raise PermissionError("simulated replacement denied")

    monkeypatch.setattr(session.os, "replace", denied)
    raises(ValueError, save_workspace, path, *workspace, match="无法保存")
    assert path.read_bytes() == before
    assert list(path.parent.glob(f".{path.name}.*.tmp")) == []


def test_invalid_input_never_touches_existing_file(snapshot, workspace):
    path, _ = snapshot
    before = path.read_bytes()
    regions, analyses, sources, state = workspace
    analyses[id(regions[0])]["fractions"][0] = float("nan")
    raises(ValueError, save_workspace, path, regions, analyses, sources, state)
    assert path.read_bytes() == before


@pytest.mark.parametrize("kind", ["empty", "same-object", "dangling-result", "bad-meta", "bad-key", "bad-ndarray", "wrong-refined", "huge-number"])
def test_bad_in_memory_workspace_is_rejected(tmp_path, workspace, kind):
    regions, analyses, sources, state = workspace
    if kind == "empty":
        regions, analyses = [], {}
    elif kind == "same-object":
        regions.append(regions[0])
    elif kind == "dangling-result":
        analyses[-1] = call(next, iter(analyses.values()))
    elif kind == "bad-meta":
        regions[0].meta["bad"] = object()
    elif kind == "bad-key":
        regions[0].meta[1] = "non-string key"
    elif kind == "bad-ndarray":
        regions[0].counts = np.ones((2, 2))
    elif kind == "wrong-refined":
        analyses[id(regions[0])]["refined"] = {}
    else:
        regions[0].meta["huge"] = 10 ** 1000
    path = tmp_path / "invalid.json"
    raises(ValueError, save_workspace, path, regions, analyses, sources, state)
    assert not path.exists()


def test_missing_parent_save_is_user_facing_value_error(tmp_path, workspace):
    raises(ValueError, save_workspace, tmp_path / "absent" / "workspace.json", *workspace, match="无法保存")


def test_legacy_unknown_fields_are_rejected(tmp_path):
    path = tmp_path / "not-legacy.json"
    path.write_text(json.dumps({"format": "autoxps-session", "sources": [], "regions": []}), encoding="utf-8")
    raises(ValueError, read_workspace, path, match="未知字段")


def test_cyclic_metadata_is_rejected_without_replacing_file(snapshot, workspace):
    path, _ = snapshot
    before = path.read_bytes()
    regions = workspace[0]
    regions[0].meta["cycle"] = regions[0].meta
    raises(ValueError, save_workspace, path, *workspace, match="循环引用")
    assert path.read_bytes() == before


def test_excessive_metadata_depth_is_user_facing_value_error(snapshot):
    path, data = snapshot
    # JSON parsing uses fewer Python frames than recursive semantic validation.
    data["regions"][0]["meta"] = {"nested": 0}
    document = json.dumps(data).replace('"nested": 0', '"nested": ' + '{"x":' * 600 + '0' + '}' * 600)
    path.write_text(document, encoding="utf-8")
    raises(ValueError, read_workspace, path, match="会话")


def test_temporary_cleanup_error_is_user_facing_value_error(snapshot, workspace, monkeypatch):
    import autoxps.core.session as session

    path, _ = snapshot
    before = path.read_bytes()
    original_unlink = Path.unlink

    def denied(source, target):
        raise PermissionError("replacement denied")

    def unlink(target, **kwargs):
        if target.name.startswith(f".{path.name}."):
            original_unlink(target, **kwargs)
            raise PermissionError("cleanup denied after removing temporary")
        return original_unlink(target, **kwargs)

    monkeypatch.setattr(session.os, "replace", denied)
    monkeypatch.setattr(Path, "unlink", unlink)
    raises(ValueError, save_workspace, path, *workspace, match="无法保存")
    assert path.read_bytes() == before


@pytest.mark.parametrize("key,value", [
    ("source", 123), ("source_path", {}), ("import_source", 123), ("sample_id", []),
    ("source_path", None), ("sample_id", False),
    ("group", {}), ("position", []), ("group", True),
    ("hv", {}), ("hv", "1486.6"), ("hv", 0), ("hv", -1), ("hv", True),
])
def test_reserved_metadata_read_and_write_rejects_invalid_types(snapshot, workspace, key, value):
    path, data = snapshot
    previous = path.read_bytes()
    data["regions"][0]["meta"][key] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    raises(ValueError, read_workspace, path)
    path.write_bytes(previous)
    workspace[0][0].meta[key] = value
    raises(ValueError, save_workspace, path, *workspace)
    assert path.read_bytes() == previous


@pytest.mark.parametrize("group,position", [("group A", "P1"), (5, 2.5), (None, None)])
def test_reserved_metadata_keeps_valid_context_and_photon_energy(tmp_path, workspace, group, position):
    regions, analyses, sources, _ = workspace
    regions[0].meta.update(source_path=sources[0], import_source=sources[0], sample_id="fixed sample",
                           group=group, position=position, hv=1486.6)
    path = tmp_path / "metadata.json"
    call(save_workspace, path, regions, analyses, sources, {})
    meta = call(read_workspace, path)["regions"][0].meta
    assert meta["group"] == group and meta["position"] == position and meta["hv"] == 1486.6
