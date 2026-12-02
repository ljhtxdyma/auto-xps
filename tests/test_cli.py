"""命令行入口：三个子命令与参数默认值在进程内跑通（nap 的子进程与 GBK 标准流另见 test_nap.py）。"""
import json
from pathlib import Path

import pytest

from autoxps import cli
from autoxps.knowledge.library import ReferenceLibrary
from autoxps.paths import data_path
from contracts import call, raises


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """24 条谱的迷你训练集，供 train 子命令使用。"""
    from autoxps.sim.dataset import generate

    path = tmp_path_factory.mktemp("cli") / "tiny.h5"
    call(generate, call(ReferenceLibrary.load, call(data_path, "references")), n=24, seed=3, out_path=path)
    return path


def test_simulate_creates_the_output_directory_and_names_the_phase_list(tmp_path, capsys):
    out = tmp_path / "nested" / "ds.h5"
    call(cli.main, ["simulate", "--n", "16", "--seed", "3", "--out", str(out)])
    text = capsys.readouterr().out
    assert "已生成 16 条" in text and str(out) in text
    assert "Co metal" in text and "Co3O4" in text and "CoO" in text
    assert out.exists()


def test_train_reports_the_best_epoch_and_the_model_location(dataset, tmp_path, capsys):
    out = tmp_path / "model"
    call(cli.main, ["train", "--data", str(dataset), "--epochs", "2", "--batch-size", "8", "--out", str(out)])
    text = capsys.readouterr().out
    summary = json.loads((out / "best.json").read_text(encoding="utf-8"))
    assert f"训练完成: best val MAE={summary['best_val_mae']:.4f} @ epoch {summary['best_epoch']}" in text
    assert f"模型 → {out / 'best.pt'}" in text and (out / "best.pt").exists()


def test_nap_prints_cross_section_density_imfp_and_scattering_fractions(capsys):
    call(cli.main, ["nap", "--gas", "He", "--pressure", "2", "--distance-mm", "1"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "气体 He（σ_inel = 0.0045 nm^2）"
    assert lines[1].startswith("数密度 n = ") and lines[1].endswith("@ 2.0 mbar / 300.15 K")
    assert "IMFP = " in lines[2]
    assert "样品-分析器 1.0 mm 单程非弹性散射占比 = " in lines[3]
    assert "无散射主信号剩余 ≈ " in lines[4]


def test_parser_defaults_match_the_documented_commands():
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
def test_missing_or_unknown_command_is_a_usage_error(argv, capsys):
    parser = call(cli.build_parser)
    error = raises(SystemExit, parser.parse_args, argv)
    assert error.code == 2
    assert "usage:" in capsys.readouterr().err
