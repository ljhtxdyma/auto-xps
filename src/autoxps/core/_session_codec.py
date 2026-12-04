"""完整会话的严格数据校验和对象编解码；不依赖 GUI。"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np

from autoxps.core.model import XPSRegion
from autoxps.core.fit_diagnostics import BOUND_PARAMETERS, FitDiagnostics, ParameterBoundHit
from autoxps.core.results import PEAK_REFERENCE_BASIS, RAW_REFERENCE_BASIS
from autoxps.fit.refine import RefineResult

_FLAGS = {"raw": True, "model": True, "components": True,
          "residual": False, "smooth": False, "normalize": False}
_STATE_KEYS = {"sample_keys", "calibrations", "current_tab", "current_region", "view_flags",
               "overlay_indices", "view_range", "identify_rows"}
_ANALYSIS_KEYS = {"phases", "fractions", "std", "grid", "spectrum", "refined", "processing"}
_REFINED_KEYS = set(RefineResult.__dataclass_fields__)
_PROCESSING_KEYS = {"version", "parser", "grid", "measured", "overlap_points", "normalisation_peak",
                    "mc_samples", "refine"}


def _require(condition, message: str) -> None:
    if not condition:
        raise ValueError(f"会话数据无效: {message}")


def _mapping(value, allowed, required=()) -> dict:
    _require(isinstance(value, dict), "必须为对象")
    _require(set(value) <= set(allowed), "含未知字段")
    _require(set(required) <= set(value), "缺少必需字段")
    return value


def _number(value) -> float:
    _require(isinstance(value, (int, float, np.integer, np.floating)), "必须为数值")
    _require(not isinstance(value, (bool, np.bool_)), "布尔值不能代替数值")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("会话数值超出范围") from exc
    _require(np.isfinite(result), "数值必须有限")
    return result


def _sequence(value) -> list:
    _require(isinstance(value, (list, tuple, np.ndarray)), "必须为数组")
    if isinstance(value, np.ndarray):
        _require(value.ndim == 1, "数组必须是一维")
    return list(value)


def _vector(value, size=None, nonnegative=False) -> np.ndarray:
    result = np.array([_number(item) for item in _sequence(value)], dtype=float)
    if size is not None:
        _require(len(result) == size, "数组长度不匹配")
    if nonnegative:
        _require(np.all(result >= 0), "数组不允许负值")
    return result


def _grid(value) -> np.ndarray:
    result = _vector(value)
    _require(len(result) >= 2, "网格至少需要两个点")
    _require(np.all(np.diff(result) > 0), "能量网格必须严格升序")
    return result


def sources_list(value) -> list[str]:
    _require(isinstance(value, list), "sources 必须为字符串列表")
    _require(all(isinstance(item, str) for item in value), "sources 只能包含字符串")
    return list(value)


def _names(value) -> list[str]:
    names = sources_list(value)
    _require(bool(names), "相列表不能为空")
    _require(all(names), "相名不能为空")
    _require(len(set(names)) == len(names), "相名不能重复")
    return names


def _fractions(value, size: int) -> np.ndarray:
    result = _vector(value, size, nonnegative=True)
    _require(np.all(result <= 1), "相分数不能大于1")
    _require(np.isclose(result.sum(), 1.0, rtol=0, atol=1e-6), "相分数之和必须为1")
    return result


def _json_value(value):
    if value is None or isinstance(value, (str, bool)):
        return value
    if type(value) in (int, float):
        _number(value)
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return _json_object(value)
    raise ValueError("会话元数据或状态中包含非 JSON 类型")


def _json_object(value) -> dict:
    _require(isinstance(value, dict), "元数据必须为对象")
    _require(all(isinstance(key, str) for key in value), "JSON 对象键必须为字符串")
    return {key: _json_value(item) for key, item in value.items()}


def _context_value(value) -> None:
    if value is None or isinstance(value, str):
        return
    _number(value)


def _region_meta(value) -> dict:
    """来源字段有应用语义；合法 JSON 类型也不能替代路径或光子能量。"""
    result = _json_object(value)
    for key in ("source", "source_path", "import_source", "sample_id"):
        if key in result:
            _require(isinstance(result[key], str), f"{key} 必须为字符串")
    for key in ("group", "position"):
        if key in result:
            _context_value(result[key])
    if "hv" in result:
        _require(_number(result["hv"]) > 0, "hv 必须为有限正数")
    _digest_fields(result)
    return result


_HEX_DIGITS = frozenset("0123456789abcdef")


def _digest_fields(result: dict) -> None:
    """来源指纹有固定形态；合法 JSON 类型不能替代 64 位十六进制或字节数。"""
    if "source_sha256" in result:
        digest = result["source_sha256"]
        _require(isinstance(digest, str) and len(digest) == 64 and set(digest) <= _HEX_DIGITS,
                 "source_sha256 必须为 64 位小写十六进制字符串")
    if "source_bytes" in result:
        size = result["source_bytes"]
        _require(type(size) is int and size >= 0, "source_bytes 必须为非负整数")


def _region(value: dict) -> XPSRegion:
    _mapping(value, {"name", "be", "counts", "meta"}, {"name", "be", "counts", "meta"})
    _require(isinstance(value["name"], str), "区域名必须为字符串")
    be = _grid(value["be"])
    counts = _vector(value["counts"], len(be), nonnegative=True)
    return XPSRegion(value["name"], be, counts, _region_meta(value["meta"]))


def _region_payload(region) -> dict:
    _require(isinstance(region, XPSRegion), "regions 必须包含 XPSRegion")
    value = {"name": region.name, "be": region.be, "counts": region.counts, "meta": region.meta}
    validated = _region(value)
    return {"name": validated.name, "be": validated.be.tolist(),
            "counts": validated.counts.tolist(), "meta": validated.meta}


def _phase_curves(value, names, size):
    if value is None:
        return None
    result = [_phase_curve(item, size) for item in _sequence(value)]
    curve_names = [name for name, _ in result]
    _require(len(curve_names) == len(names), "逐相曲线数量不匹配")
    _require(set(curve_names) == set(names), "逐相曲线相集不匹配")
    return result


def _phase_curve(value, size):
    pair = _sequence(value)
    _require(len(pair) == 2, "逐相曲线必须为相名与数组")
    _require(isinstance(pair[0], str), "逐相曲线相名必须为字符串")
    return pair[0], _vector(pair[1], size)


def _refined(value, phases):
    if value is None:
        return None
    optional = {"normalization_peak", "phase_curves", "fraction_basis", "diagnostics"}
    data = _mapping(value, _REFINED_KEYS, _REFINED_KEYS - optional)
    names = _names(data["phases"])
    _require(set(names) == set(phases), "CNN 与精修相集不一致")
    grid = _grid(data["grid"])
    result = {"phases": names, "fractions": _fractions(data["fractions"], len(names)),
              "grid": grid, "model_curve": _vector(data["model_curve"], len(grid)),
              "phase_curves": _phase_curves(data.get("phase_curves"), names, len(grid)),
              "fraction_basis": _fraction_basis(data.get("fraction_basis", PEAK_REFERENCE_BASIS))}
    result.update(_refined_scalars(data))
    result["diagnostics"] = _fit_diagnostics(data.get("diagnostics"), len(grid))
    _diagnostic_context(result)
    return RefineResult(**result)


def _optional_metric(value, lower, upper):
    if value is None:
        return None
    result = _number(value)
    _require(lower <= result <= upper, "诊断指标超出范围")
    return result


def _fit_diagnostics(value, grid_size):
    """Absent diagnostics are historical, never reconstructed from today's library."""
    if value is None:
        return None
    keys = set(FitDiagnostics.__dataclass_fields__)
    data = _mapping(value, keys, keys)
    _require(type(data["version"]) is int and data["version"] == 1, "不支持的诊断版本")
    _require(type(data["n_points"]) is int, "诊断点数必须为整数")
    _require(2 <= data["n_points"] <= grid_size, "诊断点数超出精修网格")
    rmse = _number(data["residual_rmse"])
    _require(rmse >= 0, "诊断残差不能为负")
    result = FitDiagnostics(
        n_points=data["n_points"], residual_rmse=rmse,
        residual_lag1=_optional_metric(data["residual_lag1"], -1, 1),
        durbin_watson=_optional_metric(data["durbin_watson"], 0, 4),
        bound_hits=_bound_hits(data["bound_hits"]), version=1,
    )
    _diagnostic_metrics(result)
    return result


def _diagnostic_metrics(data):
    if data.residual_rmse == 0:
        _require(data.durbin_watson is None, "零残差的 DW 未定义")
    if data.n_points < 3 or data.durbin_watson in (None, 0):
        _require(data.residual_lag1 is None, "此残差的一阶相关未定义")


def _diagnostic_context(result):
    diagnostics = result["diagnostics"]
    if diagnostics is None:
        return
    for hit in diagnostics.bound_hits:
        if hit.parameter in ("shift_eV", "sigma_eV"):
            _require(hit.value == result[hit.parameter], "诊断参数值与精修结果不一致")


def _bound_hits(value):
    hits = tuple(_bound_hit(item) for item in _sequence(value))
    names = [hit.parameter for hit in hits]
    _require(len(names) == len(set(names)), "诊断参数边界重复")
    return hits


def _bound_hit(value):
    keys = set(ParameterBoundHit.__dataclass_fields__)
    data = _mapping(value, keys, keys)
    _require(data["parameter"] in ("shift_eV", "sigma_eV", "amplitude", "bg0", "bg1"),
             "未知诊断参数")
    _require(data["side"] in ("lower", "upper"), "未知诊断边界")
    values = {key: _number(data[key]) for key in ("value", "lower", "upper", "tolerance")}
    _validate_bound_hit(values, data["side"])
    return ParameterBoundHit(parameter=data["parameter"], side=data["side"], **values)


def _validate_bound_hit(data, side):
    lower, upper = data["lower"], data["upper"]
    _require(lower < upper, "诊断边界必须递增")
    _require(lower <= data["value"] <= upper, "诊断参数超出边界")
    expected = (upper - lower) * 1e-4
    _require(np.isfinite(expected) and expected > 0, "诊断边界跨度无效")
    _require(np.isclose(data["tolerance"], expected, rtol=1e-12, atol=0), "诊断边界容差无效")
    near = (data["value"] - lower <= data["tolerance"] if side == "lower"
            else upper - data["value"] <= data["tolerance"])
    _require(near, "诊断参数未接近所记边界")


def _fraction_basis(value):
    _require(value in (RAW_REFERENCE_BASIS, PEAK_REFERENCE_BASIS), "未知精修系数基准")
    return value


def _refined_scalars(data):
    result = {key: _number(data[key]) for key in ("shift_eV", "sigma_eV", "r_squared")}
    _require(result["sigma_eV"] >= 0, "展宽不能为负")
    _require(result["r_squared"] <= 1.0 + 1e-9, "R²不能大于1")
    peak = data.get("normalization_peak")
    if peak is not None:
        peak = _number(peak)
        _require(peak > 0, "归一化峰高必须为正")
    result["normalization_peak"] = peak
    return result


def _analysis(value, region):
    data = _mapping(value, _ANALYSIS_KEYS, {"phases", "fractions", "std"})
    names = _names(data["phases"])
    result = {"phases": names, "fractions": _fractions(data["fractions"], len(names)),
              "std": _vector(data["std"], len(names), nonnegative=True),
              "refined": _refined(data.get("refined"), names)}
    _require(("grid" in data) == ("spectrum" in data), "CNN 网格与光谱必须成对保存")
    if "grid" in data:
        result["grid"] = _grid(data["grid"])
        result["spectrum"] = _vector(data["spectrum"], len(result["grid"]), nonnegative=True)
    if "processing" in data:
        result["processing"] = _processing(data["processing"], result, region)
    return result


def _span(value, keys):
    """一段能量区间：起点、终点、点数（模型网格另含步长）。"""
    data = _mapping(value, keys)
    _require(_number(data["start_eV"]) < _number(data["stop_eV"]), "能量区间起点必须小于终点")
    _require(type(data["points"]) is int and data["points"] >= 2, "能量区间点数必须是不小于 2 的整数")
    if "step_eV" in keys:
        _require(_number(data["step_eV"]) > 0, "模型网格步长必须为正")
    return data


def _parser_record(value) -> dict:
    """解析器记录只能包含标量选项（或空值）；嵌套的辅助数据不是选项。"""
    _require(isinstance(value, dict) and all(
        item is None or type(item) in (str, bool, int, float) for item in value.values()),
        "解析器记录只能包含标量选项")
    return _json_value(value)


def _grid_agreement(grid, measured, overlap, analysis):
    """记录的模型网格须与保存的 CNN 网格一致，重叠点数须由这两个网格算得。"""
    if "grid" not in analysis:
        return
    saved = analysis["grid"]
    _require(grid["points"] == len(saved) and grid["start_eV"] == saved[0]
             and grid["stop_eV"] == saved[-1], "变换链记录的模型网格与 CNN 网格不一致")
    inside = int(np.count_nonzero((saved >= measured["start_eV"]) & (saved <= measured["stop_eV"])))
    _require(overlap == inside, "变换链记录的重叠点数与实测窗口不一致")


def _processing(value, analysis, region):
    """变换链记录：形态固定，并须与同一结果的 CNN 网格、精修结果和诊断、所属区域一致。"""
    data = _mapping(value, _PROCESSING_KEYS, _PROCESSING_KEYS)
    _require(type(data["version"]) is int and data["version"] == 1, "不支持的变换链记录版本")
    grid = _span(data["grid"], {"start_eV", "stop_eV", "step_eV", "points"})
    measured = _span(data["measured"], {"start_eV", "stop_eV", "points"})
    _require(_number(data["normalisation_peak"]) > 0, "归一化峰高必须为正")
    overlap = data["overlap_points"]
    _require(type(overlap) is int and 1 <= overlap <= grid["points"],
             "重叠点数必须是不超过网格点数的正整数")
    _require(type(data["mc_samples"]) is int and data["mc_samples"] >= 1, "采样次数必须是正整数")
    data["parser"] = _parser_record(data["parser"])
    data["refine"] = _refine_settings(data["refine"], analysis, overlap)
    _grid_agreement(grid, measured, overlap, analysis)
    window = (measured["start_eV"], measured["stop_eV"], measured["points"])
    _require(window == (float(region.be[0]), float(region.be[-1]), region.n_points),
             "变换链记录的实测窗口与区域不一致")
    return data


def _refine_settings(value, analysis, overlap):
    """精修设置只在有精修结果时记录；范围须与诊断里触界参数所记的上下界一致。"""
    refined = analysis["refined"]
    _require((value is None) == (refined is None), "精修设置与精修结果必须同时存在或同时缺失")
    if value is None:
        return None
    data = _mapping(value, {"max_shift_eV", "initial", "bounds"})
    limit = _number(data["max_shift_eV"])
    _require(limit > 0, "精修漂移范围必须为正")
    _require(isinstance(data["initial"], str) and data["initial"], "精修初值来源必须为非空字符串")
    _parameter_bounds(data["bounds"], limit)
    _bound_hit_agreement(data["bounds"], refined.diagnostics, overlap)
    return data


def _parameter_bounds(value, limit):
    """范围恰好覆盖五个有界参数，各自递增，漂移范围与精修漂移上限一致。"""
    _require(isinstance(value, dict) and set(value) == set(BOUND_PARAMETERS),
             "精修参数范围必须恰好包含五个有界参数")
    for name in BOUND_PARAMETERS:
        low, high = _vector(value[name], 2)
        _require(low < high, "精修参数范围必须递增")
    _require(_vector(value["shift_eV"], 2).tolist() == [-limit, limit],
             "漂移范围必须与精修漂移上限一致")


def _bound_hit_agreement(bounds, diagnostics, overlap):
    """实际拟合点数须与记录的重叠点数一致；诊断里触界参数所记的上下界须与记录的范围一致。"""
    if diagnostics is None:
        return
    _require(diagnostics.n_points == overlap, "变换链记录的重叠点数与实际拟合点数不一致")
    for hit in diagnostics.bound_hits:
        _require(_vector(bounds[hit.parameter], 2).tolist() == [hit.lower, hit.upper],
                 "精修参数范围与诊断记录的边界不一致")


def _analysis_payload(result, region) -> dict:
    _require(isinstance(result, dict), "分析结果必须为对象")
    data = dict(result)
    refined = data.get("refined")
    if refined is not None:
        _require(isinstance(refined, RefineResult), "精修结果类型错误")
        data["refined"] = asdict(refined)
    validated = _analysis(data, region)
    if validated["refined"] is not None:
        validated["refined"] = asdict(validated["refined"])
        if validated["refined"]["diagnostics"] is None:
            validated["refined"].pop("diagnostics")
    return _arrays_to_json(validated)


def _arrays_to_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _arrays_to_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_arrays_to_json(item) for item in value]
    return value


def _index(value, count):
    _require(type(value) is int, "区域引用必须为整数")
    _require(0 <= value < count, "区域引用越界")
    return value


def _indices(value, count):
    result = [_index(item, count) for item in _sequence(value)]
    _require(len(set(result)) == len(result), "区域引用不能重复")
    return result


def _flags(value):
    _mapping(value, _FLAGS)
    _require(all(type(item) is bool for item in value.values()), "显示开关必须为布尔值")
    return {**_FLAGS, **value}


def _view_range(value):
    if value is None:
        return None
    ranges = _sequence(value)
    _require(len(ranges) == 2, "显示范围需要X和Y两轴")
    result = [_vector(bounds, 2).tolist() for bounds in ranges]
    _require(all(lo < hi for lo, hi in result), "显示范围必须升序且非零")
    return result


def _identify_rows(value):
    rows = [_sequence(row) for row in _sequence(value)]
    _require(all(len(row) == 6 for row in rows), "归属表每行必须有6列")
    _require(all(not isinstance(cell, (dict, list, tuple, np.ndarray))
                 for row in rows for cell in row), "归属表单元格必须为标量")
    return _json_value(rows)


def _calibrations(value, sample_keys):
    _require(isinstance(value, dict), "校准必须为对象")
    _require(set(value) <= set(sample_keys), "校准引用了不存在的样品")
    return {key: _number(shift) for key, shift in value.items()}


def _current_tab(value, count):
    if isinstance(value, str):
        _require(value in {"log", "identify"}, "未知选中页面")
        return value
    return _index(value, count)


def normalize_state(value, regions):
    """补全状态默认值，同时检查所有样品和区域引用。"""
    from autoxps.core.context import sample_key

    _mapping(value, _STATE_KEYS)
    expected = [sample_key(region) for region in regions]
    keys = sources_list(value.get("sample_keys", expected))
    _require(keys == expected, "样品引用与区域来源不一致")
    return {"sample_keys": keys, "calibrations": _calibrations(value.get("calibrations", {}), keys),
            "current_tab": _current_tab(value.get("current_tab", 0), len(regions)),
            "current_region": _index(value.get("current_region", 0), len(regions)),
            "view_flags": _flags(value.get("view_flags", {})),
            "overlay_indices": _indices(value.get("overlay_indices", []), len(regions)),
            "view_range": _view_range(value.get("view_range")),
            "identify_rows": _identify_rows(value.get("identify_rows", []))}


def _decode_analyses(value, regions):
    result = {}
    for item in _sequence(value):
        _mapping(item, {"region_index", "result"}, {"region_index", "result"})
        index = _index(item["region_index"], len(regions))
        key = id(regions[index])
        _require(key not in result, "同一区域含重复分析结果")
        result[key] = _analysis(item["result"], regions[index])
    return result


def encode_workspace(regions, analyses, sources, state) -> dict:
    regions = _sequence(regions)
    _require(bool(regions), "没有可保存的光谱区域")
    _require(len({id(region) for region in regions}) == len(regions), "区域对象不能重复引用")
    _require(isinstance(analyses, dict), "analyses 必须为对象")
    identities = {id(region): index for index, region in enumerate(regions)}
    _require(set(analyses) <= set(identities), "分析结果引用了不存在的区域")
    return {"regions": [_region_payload(region) for region in regions],
            "analyses": [{"region_index": identities[key],
                          "result": _analysis_payload(result, regions[identities[key]])}
                         for key, result in analyses.items()],
            "sources": sources_list(sources), "state": normalize_state(state, regions)}


def decode_workspace(data) -> dict:
    fields = {"format", "version", "regions", "analyses", "sources", "state"}
    _mapping(data, fields, fields)
    regions = [_region(item) for item in _sequence(data["regions"])]
    _require(bool(regions), "会话没有光谱区域")
    return {"regions": regions, "analyses": _decode_analyses(data["analyses"], regions),
            "sources": sources_list(data["sources"]), "state": normalize_state(data["state"], regions)}
