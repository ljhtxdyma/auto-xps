# AutoXPS

XPS 数据导入、参考谱组分估计与拟合分析的 Windows 桌面软件。使用 PySide6 工作区组织样本，通过 PyTorch CNN 估计 Co 2p、Cu 2p、Fe 2p 参考组分，再以 lmfit 精修，保存完整会话并导出 Excel 报告。

**当前结果是参考谱混合系数，不是原子或质量分数。** CNN 采样标准差不是精修置信区间；高 R² 也不能证明化学组成正确。既有本机科学验收仍有未达标案例，见[验证范围与限制](docs/public/validation.md)。

## 从源码启动

建议 Windows 10/11 x64、Python 3.12 和 Git。从 PowerShell 执行：

```powershell
git clone https://github.com/ljhtxdyma/auto-xps.git
cd auto-xps
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
# CPU 版 PyTorch；已有适用版本时可省略这一行
.\.venv\Scripts\python.exe -m pip install "torch==2.13.0+cpu" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e . -c requirements/windows-py312.txt
.\.venv\Scripts\python.exe -m autoxps
```

源码中包含 Co/Cu/Fe 参考谱及本项目训练的三个模型。没有品牌图片时，程序使用内置纯色开场画面；自定义图标不显示。公开仓库不包含私有教材知识库，因此**化学态归属当前不可用**：该入口仍显示，点击会报告知识库文件缺失。数据导入、CNN/精修、会话与报告不以该知识库为前提。

这是源码分发。GitHub 仓库不包含本机使用的完整便携包、教材、实验数据或品牌资产。当前冻结打包脚本要求这些本机资源，不能据上述安装步骤宣称公开便携包已经可构建或经过验证。详细环境、检查和打包边界见[开发指南](DEVELOPMENT.md)。

## 使用与格式范围

“打开”或拖入数据 → 选择样本/区域 → “分析当前”或“分析全部” → 检查曲线、残差及分析说明 → 保存会话或导出报告。逐步操作、各列结果的含义和常见问题的排查见[使用指南](docs/public/user-guide.md)；使用指南也可以在程序里读：菜单“帮助 → 使用指南”（F1）。

| 输入 | 当前实现范围 |
|---|---|
| CSV / TXT / DAT / ASC | 明确的两列单谱文本；含 PHI MultiPak 的 ASCII 谱图导出 |
| KherveFitting JSON | 独立实现的数据适配，保留样本和区域身份 |
| Thermo | VGD 单谱；VGX 收集同目录树 VGD；Avantage BE/eV Excel 导出 |
| PHI / ULVAC-PHI | SPE / PRO 的已验证布局，区域、循环、位置分别保留；MultiPak ASCII 谱图导出按两列文本读入 |
| Kratos Vision | DSET major 2 普通谱布局；不等于全部岛津格式兼容 |
| VAMAS | VMS / VAMAS / NPL，限定已支持的实验模式 |

未知版本、轴类型和多维布局可能被明确拒绝。详见[格式与限制](docs/public/formats.md)，不要只根据厂商名或文件后缀推断兼容性。

## 开发维护

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -c requirements/windows-py312.txt
git config core.hooksPath .githooks
.\.venv\Scripts\python.exe -m pytest -q "@quality/public-tests.txt"
```

`public-source-tests` 是不依赖私有资料的公开测试白名单，**不替代完整质量门**。完整本机环境仍必须通过 `quality\check.cmd`：覆盖率 ≥85%、每函数圈复杂度 ≤8、CRAP ≤8。公开源码和本机完整验收的区别见[验证说明](docs/public/validation.md)。

以 `main` 为稳定源码基线，功能在 `feature/*`、修复在 `fix/*`、文档在 `docs/*` 分支完成，经测试和 PR 合并。公开推送受 `publication.toml` 白名单及提交历史检查约束；不要上传本地 `local/pre-publication-*` 历史或使用 `push --all`、`--mirror`、强制推送。详见[贡献流程](CONTRIBUTING.md)。

## 文档与许可

- [文档导航](docs/README.md)、[使用指南](docs/public/user-guide.md)、[功能地图](docs/features.md)、[架构与数据合同](docs/architecture.md)
- [精修诊断定义](docs/fit-diagnostics.md)、[导入器维护](docs/importer-maintenance.md)
- [开源研究、采用决定与路线图](docs/public/open-source.md)
- [更新记录](CHANGELOG.md)、[安全报告](SECURITY.md)

自有代码采用 [Apache-2.0](LICENSE)。内嵌 VAMAS 代码、参考谱、DSET LGPL 字段定义及依赖分别保留其来源和许可，详见[第三方声明](LICENSE-NOTICES.md)。调研一个项目不表示已复制或集成其代码。

作者：刘嘉辉 / 胡云，苏州国家实验室分析测试与仪器平台。
