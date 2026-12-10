"""命令行入口：三个子命令与参数默认值在进程内跑通（nap 的子进程与 GBK 标准流另见 test_nap.py）。"""
import importlib
import json
from pathlib import Path

import pytest

from autoxps.knowledge.library import ReferenceLibrary
from autoxps.paths import data_path
from contracts import call, raises


@pytest.fixture(scope="module")
def cli():
    """在夹具里导入命令行模块：`if __name__ == "__main__"` 守卫被变异后，导入就会按当前的命令行参数
    启动程序并退出；这里按契约报出（断言失败），而不是在收集阶段退出整个测试进程。"""
    return call(importlib.import_module, "autoxps.cli")


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """24 条谱的迷你训练集，供 train 子命令使用。"""
    from autoxps.sim.dataset import generate

    path = tmp_path_factory.mktemp("cli") / "tiny.h5"
    call(generate, call(ReferenceLibrary.load, call(data_path, "references")), n=24, seed=3, out_path=path)
    return path


def test_simulate_creates_the_output_directory_and_names_the_phase_list(cli, tmp_path, capsys):
    out = tmp_path / "nested" / "ds.h5"
    call(cli.main, ["simulate", "--n", "16", "--seed", "3", "--out", str(out)])
    text = capsys.readouterr().out
    assert "已生成 16 条" in text and str(out) in text
    assert "Co metal" in text and "Co3O4" in text and "CoO" in text
    assert out.exists()


def test_train_reports_the_best_epoch_and_the_model_location(cli, dataset, tmp_path, capsys):
    out = tmp_path / "model"
    call(cli.main, ["train", "--data", str(dataset), "--epochs", "2", "--batch-size", "8", "--out", str(out)])
    text = capsys.readouterr().out
    summary = json.loads((out / "best.json").read_text(encoding="utf-8"))
    assert f"训练完成: best val MAE={summary['best_val_mae']:.4f} @ epoch {summary['best_epoch']}" in text
    assert f"模型 → {out / 'best.pt'}" in text and (out / "best.pt").exists()


def test_nap_prints_cross_section_density_imfp_and_scattering_fractions(cli, capsys):
    """数值取自后端函数，这里钉的是命令行的换算与写法：自由程从 nm 换成 mm，占比写成百分数，
    剩余信号是 1 减占比。"""
    from autoxps.sim.backends.nap import gas_number_density_nm3, imfp_nm, inelastic_scattering_fraction

    call(cli.main, ["nap", "--gas", "He", "--pressure", "2", "--distance-mm", "1"])
    lines = capsys.readouterr().out.splitlines()
    density = call(gas_number_density_nm3, 2.0, 300.15)
    imfp_mm = call(imfp_nm, "He", 2.0, 300.15) / 1e6
    fraction = call(inelastic_scattering_fraction, "He", 2.0, 1.0, 300.15)
    assert lines[0] == "气体 He（σ_inel = 0.0045 nm^2）"
    assert lines[1] == f"数密度 n = {density:.3e} nm^-3  @ 2.0 mbar / 300.15 K"
    assert lines[2] == f"非弹性平均自由程 IMFP = {imfp_mm:.3f} mm"
    assert lines[3] == f"样品-分析器 1.0 mm 单程非弹性散射占比 = {fraction * 100:.1f}%"
    assert lines[4] == f"无散射主信号剩余 ≈ {(1.0 - fraction) * 100:.1f}%"


def test_parser_defaults_match_the_documented_commands(cli):
    parser = call(cli.build_parser)
    nap = call(parser.parse_args, ["nap"])
    assert (nap.command, nap.gas, nap.pressure, nap.distance_mm, nap.temperature) == (
        "nap", "N2", 1.0, 0.5, 300.15)
    simulate = call(parser.parse_args, ["simulate"])
    assert (simulate.n, simulate.seed, simulate.refs, simulate.out) == (
        50000, 1, cli.DEFAULT_REFS, Path("data/datasets/co2p.h5"))
    train = call(parser.parse_args, ["train", "--data", "d.h5"])
    assert (train.epochs, train.batch_size, train.lr, train.seed, train.out) == (
        100, 128, 1e-3, 0, Path("data/models/co2p"))
    assert (nap.func, simulate.func, train.func) == (cli.cmd_nap, cli.cmd_simulate, cli.cmd_train)


@pytest.mark.parametrize("argv", [[], ["unknown"], ["train"]])
def test_missing_or_unknown_command_is_a_usage_error(cli, argv, capsys):
    parser = call(cli.build_parser)
    error = raises(SystemExit, parser.parse_args, argv)
    assert error.code == 2
    assert "usage:" in capsys.readouterr().err
