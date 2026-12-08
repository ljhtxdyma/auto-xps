"""Kfitting / Avantage / VAMAS 导入器测试。"""
import shutil
from pathlib import Path

import pytest

from autoxps.core.importers import sniff_and_import
from autoxps.core.importers.avantage import read_avantage
from autoxps.core.importers.kfitting import read_kfitting
from autoxps.core.importers.vamas import read_vamas
from contracts import call, raises

DATA = Path(__file__).parent / "data"


def test_kfitting_loads_all_core_levels():
    regions = call(read_kfitting, DATA / "CoOx.json")
    names = [r.name for r in regions]
    assert "Co2p" in names and "Co2p1" in names
    co2p = call(next, (r for r in regions if r.name == "Co2p"))
    assert len(co2p.be) == len(co2p.counts) > 100
    # json 内 BE 为降序 → 模型统一升序
    assert co2p.be[0] < co2p.be[-1]
    assert co2p.counts.max() > 0


def test_kfitting_rejects_non_kfitting_json(tmp_path):
    f = tmp_path / "plain.json"
    f.write_text('{"foo": 1}', encoding="utf-8")
    raises(ValueError, read_kfitting, f, match="Kfitting")


def test_kfitting_rejects_empty_and_wrong_type_core_levels(tmp_path):
    f1 = tmp_path / "empty.json"
    f1.write_text('{"Core levels": {}}', encoding="utf-8")
    raises(ValueError, read_kfitting, f1, match="Kfitting")
    f2 = tmp_path / "list.json"
    f2.write_text('{"Core levels": [1, 2]}', encoding="utf-8")
    raises(ValueError, read_kfitting, f2, match="Kfitting")


def test_avantage_finds_scan_sheets():
    regions = call(read_avantage, DATA / "Ag_Metal_Avantage.xlsx")
    names = [r.name for r in regions]
    assert "Ag3d" in names and "Survey" in names
    ag3d = call(next, (r for r in regions if r.name == "Ag3d"))
    # 表头声明 Elements=201，实际数据行约 201
    assert 190 <= ag3d.n_points <= 210
    # 原始 BE 降序 → 升序；Ag 3d 区域实测 360.08–380.08 eV
    assert ag3d.be[0] < ag3d.be[-1]
    assert 360 < ag3d.be[0] < 361 and 380 < ag3d.be[-1] < 381
    assert ag3d.counts.max() > 1000


def test_avantage_rejects_wrong_workbook(tmp_path):
    import openpyxl

    f = tmp_path / "other.xlsx"
    wb = openpyxl.Workbook()
    wb.save(f)
    raises(ValueError, read_avantage, f, match="Scan")


def test_vamas_loads_co_references():
    regions = call(read_vamas, DATA / "Co_references.vms")
    assert len(regions) == 3
    r0 = regions[0]
    assert r0.name == "Co2p"  # 来自 spectrum_type，非文件名回退
    assert r0.n_points == 701
    assert r0.be[0] < r0.be[-1]
    assert r0.counts.max() > 0


def test_vamas_rejects_garbage(tmp_path):
    f = tmp_path / "bad.vms"
    f.write_text("not a vamas file\n", encoding="utf-8")
    raises(ValueError, read_vamas, f, match="VAMAS")


def test_sniff_dispatches_all_formats():
    assert len(call(sniff_and_import, DATA / "CoOx.json")) >= 2
    assert len(call(sniff_and_import, DATA / "Ag_Metal_Avantage.xlsx")) == 4
    assert len(call(sniff_and_import, DATA / "Co_references.vms")) == 3


# ---------- Thermo Avantage 原生 VGD ----------

THERMO = DATA / "thermo"


def test_vgd_single_file_cu2p():
    """单文件 VGD：点数/能量轴/物理峰位（方向回归锁）+ 文件内 hv。"""
    from autoxps.core.importers.vgd import read_vgd_file

    region = call(read_vgd_file, THERMO / "4" / "Group" / "Cu2p Scan.VGD")
    assert region.name == "Cu2p"
    assert region.n_points == 451
    assert region.meta["hv"] == pytest.approx(1486.68, abs=0.01)  # 从属性流读出
    assert region.be[0] == pytest.approx(925.0, abs=0.02)  # 升序
    assert region.be[-1] == pytest.approx(970.0, abs=0.02)
    peak = region.be[int(region.counts.argmax())]
    assert peak == pytest.approx(932.6, abs=0.3)  # Cu 2p3/2 教科书位
    assert region.meta["origin"] == "Thermo VGD"


def test_vgd_third_party_file_matches_recorded_shape_and_peak():
    """第三方 Thermo 样例的点数、能量范围与峰值回归；未执行独立解析库。"""
    import numpy as np

    from autoxps.core.importers.vgd import read_vgd_file

    region = call(read_vgd_file, DATA / "thermo3" / "Ni2p Scan.VGD")
    assert region.n_points == 451
    assert region.meta["hv"] == pytest.approx(1486.68, abs=0.01)
    assert region.be[-1] == pytest.approx(890.08, abs=0.02)
    peak = region.be[int(region.counts.argmax())]
    assert 852.0 <= peak <= 857.5  # Ni 2p3/2 物理区间
    assert float(np.max(region.counts)) == pytest.approx(69246.5, rel=0.001)


def test_vgd_survey_and_sniff():
    """宽扫（步长 1 eV）+ 嗅探入口（.vgd 扩展与目录递归）。"""
    region = call(sniff_and_import, THERMO / "4" / "Group" / "XPS Survey.VGD")[0]
    assert region.name == "XPS Survey"
    assert region.n_points == 1361
    assert region.be[0] == pytest.approx(-10.0, abs=0.05)
    assert region.be[-1] == pytest.approx(1350.0, abs=0.05)

    regions = call(sniff_and_import, THERMO)
    names = [r.name for r in regions]
    assert names == ["P4·Cu2p", "P4·XPS Survey"]  # 位置前缀 + 排序
    assert call(sniff_and_import, THERMO)[0].n_points == 451


def test_vgd_rejects_non_ole(tmp_path):
    """非 OLE2 文件给出行内可读错误。"""
    from autoxps.core.importers.vgd import read_vgd_file

    bad = tmp_path / "bad.VGD"
    bad.write_bytes(b"not an ole file" * 10)
    raises(ValueError, read_vgd_file, bad, match="VGD")


def test_vamas_kratos_map_ke_axis_and_bam_human_fit():
    """岛津/Kratos Axis MAP 块（上游注释双 pop bug 已修）+ 动能轴换算。

    对照 BAM 认证标准物质发表的人工 C1s 拟合（Zenodo 4986068）：
    平移其标定 +3.40 eV 后逐点一致（r=1.000，机器精度）。
    """
    import numpy as np

    regions = call(read_vamas, DATA / "bam_jrc620001.vms")
    names = [r.name for r in regions]
    assert "Ti2p" in names and "C1s" in names
    ti = call(next, (r for r in regions if r.name == "Ti2p"))
    assert ti.be[0] == pytest.approx(447.5, abs=0.1)  # KE 轴已换算为 BE
    assert 453.0 < ti.be[int(ti.counts.argmax())] < 459.0

    fit = np.loadtxt(DATA / "bam_jrc620001-c1s.dat", skiprows=1)
    order = np.argsort(fit[:, 0])
    e_fit, ms = fit[order, 0], fit[order, 1]
    c1 = call(next, (r for r in regions if r.name == "C1s"))
    common = np.linspace(e_fit.min(), e_fit.max(), 400)
    a = np.interp(common, e_fit, ms)
    b = np.interp(common, c1.be + 3.40, c1.counts)
    assert np.corrcoef(a, b)[0, 1] > 0.999  # 与发表的人工拟合逐点一致


def test_vgd_source_energy_scan_unit():
    """源能量扫描：Al/Mg 优先级、未命中回退。"""
    import struct as _struct

    from autoxps.core.importers.vgd import HV_AL_KA, HV_MG_KA, _scan_float32_in

    al_blob = b"\x00" * 8 + _struct.pack("<f", 1486.68)
    mg_blob = _struct.pack("<f", 1253.6)
    assert call(_scan_float32_in, [al_blob], 1480.0, 1490.0) == pytest.approx(1486.68)
    assert call(_scan_float32_in, [mg_blob], 1480.0, 1490.0) is None
    assert call(_scan_float32_in, [mg_blob], 1250.0, 1260.0) == pytest.approx(1253.6)
    assert call(_scan_float32_in, [b"\x00" * 64], 1480.0, 1490.0) is None
    assert HV_AL_KA == 1486.6 and HV_MG_KA == 1253.6


def test_vamas_clips_negative_baseline():
    """回归：原始 VAMAS 负基线噪声裁到 0（EX502-06 Specs 文件曾崩溃）。"""
    from autoxps.core.importers import sniff_and_import

    path = Path(r"E:\KherveFitting\xpsdeeplearning\src\xpsdeeplearning\data\measured\EX502-506 Fe, Ni, Co mixed oxides.vms")
    if not path.exists():
        pytest.skip("外部数据集不在本机")
    regions = call(sniff_and_import, path)
    assert len(regions) == 68
    assert all((r.counts >= 0).all() for r in regions)


def test_vgx_synthetic_project_harvests_sibling_vgds(tmp_path):
    """VGX 工程（合成 fixture）：OLE 魔数校验 + 收割旁挂 VGD 树（P<n> 前缀）。"""
    from autoxps.core.importers.vgd import read_vgx

    group = tmp_path / "3" / "Group"
    group.mkdir(parents=True)
    shutil.copy2(DATA / "thermo3" / "Ni2p Scan.VGD", group / "Ni2p Scan.VGD")
    vgx = tmp_path / "Experiment.VGX"
    vgx.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 32)

    regions = call(read_vgx, vgx)
    assert len(regions) == 1
    assert regions[0].name.startswith("P3·")
    assert regions[0].n_points == 451

    bad = tmp_path / "fake.VGX"
    bad.write_bytes(b"plain text, not ole")
    raises(ValueError, read_vgx, bad, match="Avantage")


def test_vgx_real_experiment_file():
    """真实赛默飞工程文件：选 Experiment.VGX 即得全部 38 个区域。"""
    vgx = Path(r"E:\KherveFitting\Experiment\Experiment.VGX")
    if not vgx.exists():
        pytest.skip("外部实验数据不在本机")
    regions = call(sniff_and_import, vgx)
    assert len(regions) == 38
    names = [r.name for r in regions]
    assert "P4·Cu2p" in names and "P4·CuLM2" in names and "P13·C1s" in names
    assert all(r.meta["hv"] == pytest.approx(1486.68, abs=0.01) for r in regions)


def test_phi_spe_synthetic_roundtrip(tmp_path):
    """PHI spe 导入器：合成最小文件（头+二进制尾对齐 float32 计数）。"""
    import numpy as np

    from autoxps.core.importers.phi import read_spe

    n = 21
    counts = np.linspace(500.0, 2000.0, n)  # 升序计数 ↔ 降序 BE 单调谱
    header = (
        "SOFH\r\nPlatform: PC\r\nTechnique: XPS\r\nFileType:  SPECTRUM\r\n"
        "NoSpectralReg: 1\r\n"
        "SpectralRegDef: 1 1 C1s 11 %d -1.0000 298.0000 278.0000 297.0000 279.0000 0.0 140.00 AREA\r\n"
        "XraySource: Al 1486.6 mono\r\nEOFH\r\n" % n
    )
    blob = b"\x01" * 40 + counts.astype("<f4").tobytes()
    f = tmp_path / "synthetic.100.spe"
    f.write_bytes(header.encode("ascii") + blob)

    region = call(read_spe, f)
    assert region.name == "C1s" and region.n_points == n
    assert region.meta["hv"] == pytest.approx(1486.6)
    assert region.be[0] == pytest.approx(278.0) and region.be[-1] == pytest.approx(298.0)
    assert region.counts[0] == pytest.approx(2000.0)  # 高 BE 端 ↔ 计数末位
    assert region.meta["origin"] == "PHI spe"

    bad = tmp_path / "bad.spe"
    bad.write_bytes(b"no eofh here" + blob)
    raises(ValueError, read_spe, bad, match="EOFH")


def test_phi_spe_real_survey_peak():
    """真实 PHI spe（3M 样品 survey）：点数/轴/峰位物理区间。"""
    from autoxps.core.importers.phi import read_spe

    path = Path(r"E:\KherveFitting\XPS\3M\20210625\3M_20210625.114.spe")
    if not path.exists():
        pytest.skip("外部 PHI 数据不在本机")
    region = call(read_spe, path)
    assert region.n_points == 1301
    assert region.be[0] == pytest.approx(20.0, abs=0.5)
    assert region.be[-1] == pytest.approx(1320.0, abs=0.5)
    peak = region.be[int(region.counts.argmax())]
    assert 280 <= peak <= 290  # 表面污染碳 C1s 主导
    assert 1e3 < region.counts.max() < 1e5  # c/s 量纲


def test_phi_spe_dir_batch_with_garbage(tmp_path):
    """目录批量导入：排除非 spe、容错坏 spe（非 EOFH）、位置前缀、空目录报错。"""
    import numpy as np

    from autoxps.core.importers.phi import read_spe, read_spe_dir

    n = 11
    counts = np.linspace(300.0, 900.0, n).astype("<f4").tobytes()
    header = (
        "SOFH\r\nNoSpectralReg: 1\r\n"
        "SpectralRegDef: 1 1 O1s 6 %d -1 538 528 537 529 0 55 AREA\r\n"
        "XraySource: Al 1486.6 mono\r\nEOFH\r\n" % n
    )
    group = tmp_path / "7" / "Group"
    group.mkdir(parents=True)
    (group / "SampleA.101.spe").write_bytes(header.encode() + b"\x00" * 30 + counts)
    (group / "SampleB.102.spe").write_bytes(header.encode() + b"\x00" * 30 + counts)
    # 声明 50 点但只有 11 点数据 → 长度校验 ValueError → 目录批量容错跳过
    (group / "broken.spe").write_bytes(
        b"SOFH\r\nSpectralRegDef: 1 1 X 9 50 0 538 528\r\nEOFH\r\n" + counts
    )
    (tmp_path / "note.txt").write_text("not a spectrum", encoding="utf-8")

    regions = call(read_spe_dir, tmp_path)
    # 前缀取文件基名（PHI 文件名即样品标识）+ 排序；坏 spe 与非 spe 跳过
    assert [r.name for r in regions] == ["SampleA·O1s", "SampleB·O1s"]
    assert all(r.n_points == n for r in regions)

    empty = tmp_path / "empty"
    empty.mkdir()
    raises(ValueError, read_spe_dir, empty, match="没有 .spe")


def test_phi_spe_rejects_degenerate_region_defs(tmp_path):
    """区域定义防御：点数≤0 拒绝；升序轴为合法变体（实测 Shifted 文件）。"""
    from autoxps.core.importers.phi import read_spe

    bad_n = tmp_path / "b1.spe"
    bad_n.write_bytes(b"SOFH\r\nSpectralRegDef: 1 1 C1s 5 0 -1 298 278\r\nEOFH\r\n"
                      + b"\x00" * 40)
    raises(ValueError, read_spe, bad_n, match="区域定义异常")


def test_phi_spe_refuses_a_counts_block_cut_short_at_the_end(tmp_path):
    """计数块按声明的点数从文件尾部截取：计数紧接在头之后时，文件在末尾被截掉一两个 float32 就报
    计数块长度不符。起点若向前偏移几个字节，缺的部分正好被头尾部的字节补上，截断的文件会被读成
    完整的谱（开头多出垃圾点）；截掉三个以上时两种写法都拒绝，所以钉的是一和二。"""
    import numpy as np

    from autoxps.core.importers.phi import read_spe

    n = 11
    counts = np.linspace(300.0, 900.0, n).astype("<f4")
    header = (
        "SOFH\r\nNoSpectralReg: 1\r\n"
        "SpectralRegDef: 1 1 O1s 6 %d -1 538 528 537 529 0 55 AREA\r\n"
        "XraySource: Al 1486.6 mono\r\nEOFH\r\n" % n
    )
    for missing in (1, 2):
        truncated = tmp_path / f"cut{missing}.spe"
        truncated.write_bytes(header.encode() + counts[: n - missing].tobytes())
        raises(ValueError, read_spe, truncated, match=f"计数块长度 {n - missing} ≠ 点数 {n}")


def test_phi_spe_ascending_axis_and_shifted_real(tmp_path):
    """升序能量轴 spe：合成回环 + 真实 Shifted 文件（O1s 峰位物理校验）。"""
    import numpy as np

    from autoxps.core.importers.phi import read_spe

    n = 41
    be_axis = np.linspace(522.0, 542.0, n)  # 升序
    counts = 300 + 900 * np.exp(-((be_axis - 532.0) / 1.2) ** 2)
    header = (
        "SOFH\r\nNoSpectralReg: 1\r\n"
        "SpectralRegDef: 1 1 O1s 6 %d -1 522.0 542.0 541.0 523.0 0 55 AREA\r\n"
        "XraySource: Al 1486.6 mono\r\nEOFH\r\n" % n
    )
    f = tmp_path / "asc.100.spe"
    f.write_bytes(header.encode() + b"\x00" * 20 + counts.astype("<f4").tobytes())
    region = call(read_spe, f)
    assert region.n_points == n
    peak = region.be[int(region.counts.argmax())]
    assert peak == pytest.approx(532.0, abs=0.6)  # 峰位跟随轴序不被镜像

    real = Path(r"E:\KherveFitting\XPS\China\En Zhi\20210722 EnZhi&58th\Narrow Scan_Shifted.spe")
    if real.exists():
        r2 = call(read_spe, real)
        assert r2.n_points == 81
        assert r2.be[int(r2.counts.argmax())] == pytest.approx(532.0, abs=1.0)

    # 损坏计数块（浮点垃圾）→ 明确报损坏而非负值误导
    bad = tmp_path / "corrupt.spe"
    bad.write_bytes(header.encode() + b"\x00" * 20 + np.array(
        [1e33] * n, dtype="<f4").tobytes())
    raises(ValueError, read_spe, bad, match="损坏")
