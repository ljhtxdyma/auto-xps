"""分发运行自检：真正执行内置资源与算法路径，不代表独立科学准确性验收。"""
from __future__ import annotations

from dataclasses import asdict

import hashlib
import math
import tempfile
from pathlib import Path

import numpy as np

from autoxps.core.model import XPSRegion
from autoxps.core.results import RAW_REFERENCE_BASIS, refined_fraction_basis
from autoxps.ml.families import MODEL_FAMILIES


def fingerprint_regions(regions: list[XPSRegion]) -> list[dict]:
    """完整数组按小端 float64 哈希，验证发行包实际读取而不输出原始数组。"""
    return [{"name": region.name, "points": region.n_points,
             "be_sha256": _array_fingerprint(region.be),
             "counts_sha256": _array_fingerprint(region.counts),
             "counts_unit": str(region.meta.get("counts_unit", "")),
             "source_path": str(region.meta.get("source_path") or region.meta.get("source") or ""),
             "sample_id": str(region.meta.get("sample_id", ""))} for region in regions]


def _array_fingerprint(array: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(array, dtype="<f8").tobytes(order="C")).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _fractions_contract(values, count: int) -> None:
    array = np.asarray(values)
    _require(array.shape == (count,), "相分数数量不匹配")
    _require(bool(np.isfinite(array).all()), "相分数包含非有限值")
    _require(bool(np.all((array >= 0) & (array <= 1))), "相分数越界")
    _require(bool(np.isclose(array.sum(), 1, rtol=0, atol=1e-6)), "相分数之和不为 1")


def _reference_r_squared(refined, region: XPSRegion, grid: np.ndarray) -> float:
    observed = region.resample_onto(grid).counts
    peak = float(observed.max())
    scale = refined.normalization_peak
    _require(bool(np.isfinite(scale) and scale > 0), "精修恢复计数尺度无效")
    _require(bool(np.isclose(scale, peak, rtol=1e-8, atol=1e-8)), "精修计数尺度与实际参考峰高不符")
    total = float(np.sum((observed - observed.mean()) ** 2))
    _require(total > 0, "参考谱没有可验证的变化")
    residual = float(np.sum((observed - refined.model_curve * scale) ** 2))
    return 1 - residual / total


def _refinement_metadata(refined) -> dict:
    basis = refined_fraction_basis(refined)
    _require(basis == RAW_REFERENCE_BASIS, "运行自检要求原参考谱系数基准")
    fwhm = getattr(refined, "fwhm_eV", float("nan"))
    legacy_sigma = getattr(refined, "sigma_eV", float("nan"))
    _require(bool(np.isfinite(fwhm) and np.isfinite(legacy_sigma)), "精修展宽包含非有限值")
    _require(fwhm == legacy_sigma, "FWHM 与历史 sigma_eV 字段数值不一致")
    return {"fraction_basis": basis, "fwhm_eV": float(fwhm), "legacy_sigma_eV": float(legacy_sigma)}


def _check_refined(refined, phases: list[str], grid: np.ndarray, region: XPSRegion) -> dict:
    _require(refined is not None, "内置参考谱精修未收敛")
    metadata = _refinement_metadata(refined)
    _require(refined.phases == phases, "精修相标签错配")
    _fractions_contract(refined.fractions, len(phases))
    _require(np.shape(refined.model_curve) == grid.shape, "精修曲线长度错误")
    _require(bool(np.array_equal(refined.grid, grid)), "精修能量网格错配")
    _require(bool(np.isfinite(refined.grid).all()), "精修能量网格包含非有限值")
    _require(bool(np.isfinite(refined.model_curve).all()), "精修曲线包含非有限值")
    r_squared = _reference_r_squared(refined, region, grid)
    _require(bool(np.isfinite(r_squared) and 0.95 <= r_squared <= 1), "参考自检重算 R² 未达标")
    _require(bool(np.isfinite(refined.r_squared) and 0.95 <= refined.r_squared <= 1), "精修报告 R² 越界")
    _require(bool(np.isclose(refined.r_squared, r_squared, rtol=0, atol=1e-6)), "报告 R² 与独立重算不一致")
    return {**metadata, "r_squared": r_squared, "reported_r_squared": float(refined.r_squared),
            "fraction_sum": float(np.sum(refined.fractions)),
            "normalization_peak": float(refined.normalization_peak)}


def _check_model(family: str) -> dict:
    import torch

    from autoxps.fit.refine import refine
    from autoxps.ml.predict import PhasePredictor

    predictor = PhasePredictor.load(*MODEL_FAMILIES[family])
    library = predictor.library
    reference = library.get(library.phase_names[0])
    region = XPSRegion(family, reference.be.copy(), reference.counts.copy())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        prediction = predictor.predict(region, n_mc=5)
    _require(prediction["phases"] == library.phase_names, "CNN 与参考库相标签错配")
    _fractions_contract(prediction["fractions"], len(library.phase_names))
    std = np.asarray(prediction["std"])
    _require(std.shape == (len(library.phase_names),), "CNN 标准差数量不匹配")
    _require(bool(np.isfinite(std).all() and (std >= 0).all()), "CNN 标准差无效")
    refined = refine(region, library, prediction["fractions"])
    fitted = _check_refined(refined, library.phase_names, library.grid, region)
    fitted["diagnostics"] = _check_diagnostics(refined, region)
    return {"phases": library.phase_names, "points": len(library.grid), "mc_samples": 5,
            "cnn_fraction_sum": float(np.sum(prediction["fractions"])),
            "cnn_std_max": float(std.max()), "refinement": fitted}


def _check_diagnostics(refined, region: XPSRegion) -> dict:
    """Independently verify the shipped fit's recorded window and residual scale."""
    diagnostics = getattr(refined, "diagnostics", None)
    _require(diagnostics is not None, "运行版本缺少精修诊断")
    mask = (refined.grid >= region.be[0]) & (refined.grid <= region.be[-1])
    observed = region.resample_onto(refined.grid).counts / refined.normalization_peak
    residual = (refined.model_curve - observed)[mask]
    _require(diagnostics.version == 1, "不支持的运行诊断版本")
    _require(diagnostics.n_points == int(mask.sum()), "诊断拟合点数与实测窗口不符")
    rmse = float(np.linalg.norm(residual) / np.sqrt(len(residual)))
    _require(bool(np.isclose(diagnostics.residual_rmse, rmse, rtol=1e-10, atol=1e-14)),
             "诊断 RMSE 与独立重算不一致")
    for value, lower, upper in ((diagnostics.residual_lag1, -1, 1),
                                (diagnostics.durbin_watson, 0, 4)):
        _require(value is None or lower <= value <= upper, "运行诊断序列指标越界")
    return asdict(diagnostics)


def _check_knowledge() -> dict:
    from autoxps.identify.engine import identify_all
    from autoxps.knowledge.textbook import TextbookKB

    kb = TextbookKB.load()
    _require(len(kb.elements) >= 60, "知识库元素加载不完整")
    grid = np.linspace(280, 291, 221)
    region = XPSRegion("C1s", grid, 100 * np.exp(-((grid - 285.3) / 0.5) ** 2) + 1)
    reports = identify_all([region], kb)
    _require(len(reports) == 1, "合成 C1s 归属未返回一个区域")
    report = reports[0]
    _require(report.best is not None, "合成 C1s 没有候选")
    _require(bool(np.isclose(report.be_measured, 284.8, atol=0.05)), "C1s 自动校准未生效")
    return {"elements": len(kb.elements), "region": report.region,
            "be_measured": report.be_measured, "shift_applied": report.shift_applied}


def _vamas_document() -> str:
    """最小标准 NORM 文件；全部计数为自检合成值，不来自用户光谱。"""
    header = ["VAMAS Surface Chemical Analysis Standard Data Transfer Format 1988 May 4",
              "AutoXPS", "Runtime probe", "Synthetic", "Synthetic", 0,
              "NORM", "REGULAR", 1, 0, 0, 0, 0, 0, 1]
    block = ["C1s", "Synthetic", 2026, 1, 1, 0, 0, 0, 0, 0, "XPS",
             "Al K alpha", 1486.6, 0, 0, 0, 0, 180, "FAT", 20, 1, 0, 0,
             0, 0, 0, 0, "C", "1s", -1, "Binding Energy", "eV", 283.8, 0.5,
             1, "Counts", "counts/s", "count rate", 1, 1, 0, 0, 0, 0, 0,
             5, 10, 50, 10, 30, 50, 30, 10]
    return "\n".join(str(value) for value in header + block) + "\n"


def _check_vamas() -> dict:
    from autoxps.core.importers import sniff_and_import

    with tempfile.TemporaryDirectory(prefix="autoxps-probe-") as directory:
        path = Path(directory) / "synthetic.vms"
        path.write_text(_vamas_document(), encoding="utf-8")
        regions = sniff_and_import(path)
    _require(len(regions) == 1, "VAMAS 自检区域数错误")
    region = regions[0]
    _require(region.name == "C1s" and region.n_points == 5, "VAMAS 区域或点数错误")
    _require(bool(np.allclose(region.be, [283.8, 284.3, 284.8, 285.3, 285.8])), "VAMAS 能量轴错误")
    _require(bool(np.array_equal(region.counts, [10, 30, 50, 30, 10])), "VAMAS 计数错误")
    return {"regions": len(regions), "points": region.n_points, "peak_be": float(region.be[region.counts.argmax()])}


def _check_nap() -> dict:
    from autoxps.sim.backends.nap import imfp_nm, inelastic_scattering_fraction, loss_curve

    mean_free_path = imfp_nm("He", 1.0)
    fraction = inelastic_scattering_fraction("He", 1.0, 0.3)
    _require(0 < fraction < 1, "NAP 散射概率越界")
    _require(math.isclose(fraction, 1 - math.exp(-300000 / mean_free_path)), "NAP 自检概率与平均自由程不一致")
    loss = loss_curve("He")
    _require(bool(np.isfinite(loss).all() and np.isclose(loss.sum(), 1)), "NAP 损失函数未归一化")
    return {"gas": "He", "pressure_mbar": 1.0, "distance_mm": 0.3,
            "imfp_nm": mean_free_path, "scattering_fraction": fraction}


def _run_check(check, *args) -> dict:
    try:
        return {"passed": True, "values": check(*args)}
    except Exception as exc:
        return {"passed": False, "error": f"{type(exc).__name__}: {exc}"}


def collect_runtime_checks() -> dict:
    """执行所有路径，逐项报告错误；不会输出用户原始谱图数组。"""
    checks = {f"model_{family}": _run_check(_check_model, family) for family in ("co2p", "cu2p", "fe2p")}
    checks.update(knowledge=_run_check(_check_knowledge), vamas=_run_check(_check_vamas), nap=_run_check(_check_nap))
    errors = [f"{name}: {result['error']}" for name, result in checks.items() if not result["passed"]]
    return {"passed": not errors, "scope": "内置参考与合成数据的运行自检；不代表独立样品准确性验收",
            "checks": checks, "errors": errors}
