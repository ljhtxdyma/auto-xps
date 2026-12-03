# 维护工具入口

先读根目录 [开发维护指南](../DEVELOPMENT.md)。从仓库根运行脚本，并使用仓库 `.venv`；不要在已发布的 `dist` 内改脚本或依赖。所有验证都应保留退出码、输入指纹和输出日期。

| 工具 | 用途与边界 |
|---|---|
| `audit_workspace.py` | 全工作区只读清点、分类、结构检查与 SHA256；不跟随链接，不自动删除重复内容。 |
| `full_walkthrough.py` | 预定功能/实测案例验收，`--output` 指向 build；保留失败案例，失败退出非零。 |
| `validate_ex506.py` | EX506 同源参考、实测纯相和混合比较分别统计；人工拟合不是认证真值。 |
| `scientific_checks.py` | 上述两个验收工具共用的数值合同、固定种子及证据格式，不是独立入口。 |
| `build_release.py` | 限定工具链 PATH，在全新候选/缓存目录构建；不直接替换正式发行。 |
| `finalize_dist.py` | 补发行说明、许可和图标；候选阶段使用 `--skip-shortcut`，发布后再改桌面入口。 |
| `patch_scipy_for_pyinstaller.py` | 本机科学栈已复现的冻结兼容补丁；锚点不匹配时拒绝修改。升级 SciPy 后先验证是否仍需。 |
| `run_mutation_subset.py` | 可选变异回归子集；默认用内置清单，也可传入本次改动的模块路径。每个变异体跑全量测试，全量不可行；不替代完整工程门和科学验收，不把超时当检出。中断后重跑同一命令即可续跑（结论记在 `build/`），只有超时会重跑。 |
| `sign_exe.ps1` | 有有效代码签名证书时才手动使用；优先证书库指纹方式。未签名包不能据此宣称已签名。 |
| `validate_co2p.py`、`validate_thermo.py`、`compare_phi_human.py` | 探索性比较工具；其历史报告不能充当严格科学验收结果。优先运行上面的两个正式验收入口。 |
| `gui_screenshot.py`、`demo_nap_effect.py` | 界面/散射演示；截图存在不证明交互或科学结论正确，运行前检查输出位置。 |
| `make_icon.py`、`make_splash.py` | 使用已授权品牌素材重新生成运行资产；会更新 data/assets，普通用户无需运行。 |
| `dist_assets/` | 便携包使用说明和快捷方式辅助文件，由发行收尾脚本复制。 |

正式开发门禁在 `quality/check.cmd`。新工具优先支持明确的输入/输出参数，输出默认放带任务名的 `build/` 子目录；不得覆盖原始实验文件，也不应覆盖 `docs/archive` 中的历史证据。
