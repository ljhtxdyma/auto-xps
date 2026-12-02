# 贡献与 Git 协作

先阅读 [开发指南](DEVELOPMENT.md)、[架构与数据合同](docs/architecture.md)和 [AGENTS.md](AGENTS.md)。每次处理一个可以独立验证的问题，保留未达标案例和用户已有改动。

## 分支、提交与 PR

- `main` 保存可审阅的公共源码基线。
- `feature/<主题>` 增加功能，`fix/<主题>` 修复行为，`docs/<主题>` 改进文档。每个分支尽量只承担一个目标。
- 提交说明使用 `feat:`、`fix:`、`docs:`、`test:`、`chore:` 等前缀，正文在需要时解释原因和行为变化。
- PR 说明具体问题、最终行为、实际执行的验证及限制。存在科学失败时逐项保留，不能只展示有利结果。

提交前检查 `git status`、逐项暂存并阅读 `git diff --cached`。不要批量上传工作区缓存，不使用 `git add -f` 绕过排除规则。合并前通过适用测试与发布范围检查；本机完整资源环境仍须通过完整质量门。

```powershell
git config core.hooksPath .githooks
.\.venv\Scripts\python.exe -m pytest -q "@quality/public-tests.txt"
.\.venv\Scripts\python.exe scripts/check_publication.py
git push -u origin HEAD
```

创建 PR 的目标是 `main`。远端权限或分支规则可能变化，以 GitHub 实际设置为准；文档不声称服务端已强制所有检查。

## 公开范围是提交历史的属性

公开内容由 `publication.toml` 白名单决定。预推送钩子检查所有将发布提交的可达历史，不仅检查工作区或最新差异；启用钩子后不要绕过它。钩子是本地防误传措施，不能保证识别所有秘密或权属问题。

禁止推送 `local/pre-publication-*` 分支、全部本地分支、镜像或强制改写公共历史，即不使用 `push --all`、`push --mirror`、`push --force` 或 `--force-with-lease`。本地归档历史可能包含不允许公开的资料。正常纠错使用新提交或经审阅的 `git revert`；涉及已泄露凭据时按[安全说明](SECURITY.md)处理。

私有教材、品牌图片、现有实验夹具、训练 HDF5、完整本机便携包和维护证据不随源码公开。不要为了让某项测试通过而把这些文件添加到仓库。新增外部代码/数据必须记录来源、固定版本、许可、修改范围和分发要求，再更新白名单；项目顶层许可证不能替第三方数据重新授权。

## 验证要求

公开 CI 的 `public-source-tests` 与本机完整 `quality/check.cmd` 是不同范围。公开测试清单避免依赖未分发资料；不要将“公共测试通过”写成“所有测试通过”。完整质量门的覆盖率、复杂度和 CRAP 阈值不变。完整资源验证无法运行时，报告具体缺失项，并由有合法资源的维护者完成后续验证。

测试对生产代码的直接调用使用 `tests/contracts.py` 的契约（`call`、`raises`、`require`）：变异引擎只把用例调用阶段的断言失败算作检出，被测代码抛出的其他异常会中止整个变异运行，`with pytest.raises` 的“未抛出”也不计入检出。约定见[开发指南](DEVELOPMENT.md)。

新增格式要核对能量轴和强度全数组、单位、区域身份、异常输入及会话往返；见[导入器维护](docs/importer-maintenance.md)。模型变化要注明训练来源、划分方式、参数、参考谱基准和失败案例。不要把高 R²、同源合成集成绩或描述性残差指标当成化学正确性认证。
