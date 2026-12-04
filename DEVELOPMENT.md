# 开发与长期维护

主要开发目标为 Windows x64、Python 3.12、PySide6。`pyproject.toml` 声明 Python >=3.11，不代表每个 Python、操作系统或 GPU 组合都已验证。修改源码应在仓库中进行，不在 `.venv` 或冻结的 `dist` 内修改产品实现。

## 环境与启动

先安装 Python 3.12 和 Git，然后执行：

```powershell
git clone https://github.com/ljhtxdyma/auto-xps.git
cd auto-xps
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install "torch==2.13.0+cpu" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e . -c requirements/windows-py312.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -c requirements/windows-py312.txt
git config core.hooksPath .githooks
.\.venv\Scripts\python.exe -m autoxps
```

CPU PyTorch 适合起步；需要 GPU 时按 PyTorch 官方安装说明选择与驱动匹配的版本，并记录来源。`requirements/windows-py312.txt` 是此前本机环境版本快照，可用于约束复现实验；它不是跨平台兼容保证，也不是带下载哈希的依赖锁文件。升级依赖后重新验证，不直接将旧日志视为新环境证据。

公开源码包含参考谱和三个本项目训练的模型，足以进行相应 Co/Cu/Fe 的 CNN 与精修。品牌资产不公开，GUI 使用内置开场画面兜底。`data/knowledge/` 未分发，化学态归属入口暂未按资源可用性禁用；点击会报告缺少知识库。不要把私有教材拷入 Git 历史以消除该错误。

## 日常 Git 流程

```powershell
git switch main
git pull --ff-only origin main
git switch -c fix/describe-the-change
# 修改后只添加本次需要的明确路径
git add src/autoxps/example.py tests/test_example.py
git diff --cached
git commit -m "fix: describe the corrected behavior"
.\.venv\Scripts\python.exe scripts/check_publication.py
git push -u origin HEAD
```

示例中的文件名需替换为实际文件。推送后向 `main` 提交 PR，说明问题、最终行为、验证与未覆盖范围。提交前先看 `git status`；不要还原同事或用户的已有改动。详见[贡献指南](CONTRIBUTING.md)。

`publication.toml` 是公开范围的显式白名单，`.gitignore` 仅帮助避免误添加。`scripts/check_publication.py` 检查目标提交及全部可达历史中的路径、体积、常见秘密标记和禁止分发内容指纹；`.githooks/pre-push` 在启用后调用它，优先使用仓库 `.venv`。它不能代替人工内容和数据权属审阅。禁止推送本地 `local/pre-publication-*` 分支、`--all`、`--mirror` 或强推；若文件曾进入提交，仅在最新提交删除它不会清除可达历史。

## 两种验证范围

公开源码测试：

```powershell
.\.venv\Scripts\python.exe -m pytest -q "@quality/public-tests.txt"
```

`quality/public-tests.txt` 明确列出不依赖私有知识库、品牌或既有实验夹具的测试文件；CI 检查名为 `public-source-tests`。它检验公共源码合同，不能宣称覆盖全部导入版本或通过完整工程门。增加测试文件时，先验证其在干净公开克隆中可运行，再调整白名单；不得把删除失败测试当作修复。

维护者完整本机验证：

```powershell
.\quality\check.cmd
```

完整门需要本机维护的知识库、品牌及实验夹具，保留覆盖率 ≥85%、圈复杂度 ≤8、CRAP ≤8 的原有要求。公开克隆不能直接取得这些资源，运行全门可能失败；不能跳过失败后称完整通过。完整维护改动先做有意义的定向回归，再运行全门；科学模型或导入合同变化时，还应执行相应科学/厂商数据验收。所有记录保存命令、环境、输入及源码指纹、退出码。详见[验证说明](docs/public/validation.md)。

测试为各用例使用隔离 INI 并恢复全局异常钩子。手动 GUI 探针应将 `AUTOXPS_SETTINGS_FILE` 设为 `build` 下的绝对路径；不要清空真实用户设置来制造测试初态。可选变异测试必须在隔离副本运行，收集错误、空套件或超时不算成功检出变异。变异体数量随源码增长（2026-12-03 按当日源码实测 `src/` 共 3216 个，每个都跑全量测试、本机约 3 分钟），全量约 160 小时，且引擎在第一个非断言失败处即中止；因此按改动模块运行 `python scripts/run_mutation_subset.py <模块路径>` 并保存其输出，不得把子集结果表述为全量变异通过。引擎给每个子进程 300 秒上限，而一个变异体的全量测试本机约 3 分钟、占约 1.1 GB 内存：同时运行的这类进程不要超过 3 个，期间也不要跑别的重负载，否则单个变异体会因超时被判为基础设施错误。电脑睡眠或合盖待机同样会冻结正在跑的子进程，恢复后按超时处理，运行期间保持电脑不休眠。脚本把每个变异体的结论一得出就记入 `build/mutation-subset.json`：中断（Ctrl+C、关机、待机）后重跑同一条命令只补没有结论的个体，结论只在源码、测试、数据和引擎逐字节未变时沿用；超时最多重跑两次，泄漏、快照外导入这类基础设施错误和存活体一样只看一次就判失败。

变异引擎只把用例调用阶段的 `AssertionError` 计为检出。被测代码抛出的其他异常不计检出，还会按基础设施错误中止整个运行；`with pytest.raises(...)` 的“未抛出”同样不计检出。因此测试对生产代码的直接调用写成契约（`tests/contracts.py`）：`call(function, *args)` 约定不抛异常，`raises(ValueError, function, *args, match=...)` 约定抛出异常并代替 `with pytest.raises`，`require(condition, message)` 断言界面动作已生效（界面多把失败转成状态栏提示而不抛异常）。测试函数和测试方法、夹具、辅助函数和直接调用的嵌套函数里，对 `autoxps` 函数与类的调用、对生产类名的调用（`ReferenceLibrary.load(...)`）、对生产对象私有方法的调用（`win._on_export_clicked()`）都写成 `call(...)`；按条件查找写成 `call(next, (r for r in items if ...))`，读取变异后可能缺失的结果键、下标或属性写成 `call(getitem, result, "fractions")` 或 `call(getattr, predictor, "library")`；返回列表或元组的函数同样经 `call(getitem, call(f, x), 0)` 取项，结果变短时是断言失败而不是 IndexError。`call(...)` 的参数里的生产调用同样写成契约（`call(f, call(g, x))`），参数在用例的调用阶段求值，那里的异常同样会漏出。`with pytest.raises(...)` 块和带 `except` 的 `try` 块里的调用不改写，那里的异常本是预期；传给 `raises` 的 `lambda` 和嵌套函数、`call(next, (... for ... in ...))` 里的生成式是被测对象，改写会把预期异常变成断言失败，也不改写；其余推导式立即求值，其中的调用同样改写。夹具中的第一次契约失败就中止这个夹具，并延后到用例调用阶段以断言报出；夹具的返回值是一个占位值，依赖它的夹具和后续用例对它的任何使用也都是断言失败。可能返回 `None` 的函数（例如精修放弃时）先 `assert fitted is not None` 再取属性：直接取属性报的是 AttributeError，不算检出。契约结果里的元组和列表同样不直接解包：先 `packed = call(f, x)`，再逐项 `call(getitem, packed, 0)`，被测函数少返回一项时是断言失败，而不是测试代码里的 ValueError。

契约让意图明确，但漏写一处不该中止整轮变异，所以 `tests/contracts.py` 的钩子另有一条兜底规则：异常的回溯里只要途经了生产代码（项目内、`tests/` 之外的帧），就按同一条契约处理——用例调用阶段计为断言失败，夹具阶段中止该夹具并交给用例占位值。判断时跳过标准库和第三方库的帧，库抛出的异常算不算取决于调用它的是生产代码还是测试代码。回溯只在测试代码里的异常不算，例如直接对变异后长度不对的结果做运算；这类测试要先断言结果的形状（`require(mixed.shape == grid.shape, "...")`）或把该运算写成 `call(...)`，否则运行器仍按基础设施错误中止。测试启动的分析线程由 `tests/conftest.py` 登记，每例的拆除阶段先停稳仍在运行的线程，再收尾夹具：析构运行中的 `QThread` 是 Qt 的致命错误，会让整个测试进程中止，运行器因此拿不到任何证据。

存活变异体先判断它是不是等价的。引擎给数字常量加一，读取缓冲大小这类“容量”常量对任何实际输入都等价，补测试检出不了；这类常量应由数据自身的长度导出（例如 `stream.readline(len((_BOM + _VAMAS_SIGNATURE) + b"\r\n"))`），不要为它编造贴着缓冲边界的输入。同理，给本就不改变结果的操作加前置判断（没有负值时裁剪不改变任何值）只会多出一个等价的阈值变异体，这样的判断直接去掉。校验规则自身的边界（例如光源能量“有限正数”，阈值写在 0）则要用测试钉住：零点以上的正数也要接受。运行器也不把 `pytest.fail()` 当作检出证据，用例里的失败一律写成断言或契约。

等价的还有一种：写出的文件本就相同。`ws.set_column(0, 0, 35)` 里把 0 换成 1，xlsxwriter 会把首末列排序，后一次设置覆盖前一次，工作簿里的列宽不变。逐列设置宽度的相邻几行都是这样，不要为它们编造断言；要钉住的是最终读回的每列宽度（按首末列的范围比较，openpyxl 会把相邻的同宽列并成一组）。

启动 Python 子进程的测试要把环境变量换成 `contracts.child_environment(**overrides)`。隔离运行器只把它那份快照的 `src` 放进本进程的 `sys.path`，子进程不继承；不换的话子进程通过可编辑安装导入工作区里的源码，对变异体视而不见，报告的存活体是假的。自检、否决类的生产代码只在“一切正常”的输入上被执行时，放宽或绕过它的变异体同样会存活：每条否决规则至少配一个本应被它拒绝的输入，报出的是哪一条错误信息也要核对（`raises(..., match=...)`），否则前一条规则替它拦下时看不出这条规则已经失效。

默认值是行为的一部分。`tougaard_background` 的 C、`build_loss` 的截止能量、`shirley_background` 的迭代次数此前只以显式传参的方式被调用，改动默认值的变异体全部存活；每个有默认值的关键参数都要有一个按默认值调用的用例，结果等于显式传入该默认值的调用。没人用到的默认值直接去掉，让调用方必须显式传入：私有写入函数的 `energy_shift=0.0` 就是这样一个只会在调用方遗忘时悄悄写出未校准结果的默认值。按名称取工作表、按标签找行、打开导出的文件之前，先断言它存在：被测代码没有写出这张表时，直接取表抛出的 KeyError 只在测试代码里，运行器按基础设施错误中止整轮，而不是记一次检出。

运行器为了施加变异会先导入目标模块。入口模块（`autoxps/cli.py`、`autoxps/__main__.py`）末尾的 `if __name__ == "__main__":` 守卫一旦被变异成恒真，导入这一步就会执行 `main()`，结果是提前退出或超时，整轮按基础设施错误中止。这是运行方式的限制而不是测试缺口：这两个模块的子集变异目前跑不完，把入口调用移出被导入的模块或调整运行器之后才能纳入。

模块级的运算被变异后同样在导入阶段出错：`report/xlsx.py` 第 24 行把几段说明用 `+` 连接，`+` 换成 `-` 后导入即抛 TypeError，测试进程在收集阶段失败，整轮同样按基础设施错误中止。这与入口模块是同一类限制，不是测试缺口；补跑前先用导入探针找出这类变异体，单列为“导入即失败”，不计入检出。新的模块级常量尽量写成无可变异运算的形式（字符串用相邻字面量拼接或 f-string），这类变异体就不会产生。

`in` 换成 `not in` 这类变异还可能让被测代码进入死循环（`report/xlsx.py` 第 141 行的表名查重循环），子进程到 300 秒上限被终止，同样按基础设施错误处理：官方引擎对它给不出结论，只能在超时更长、逐体不中止的预检里判定它。

引擎按节点的起始行列和类型定位要替换的运算符。`a + b + c`、`a + b - c` 这类不加括号的连续算术运算，内外两层起点相同，被替换的都是外层：两个运算符同类时外层的变异体被重复生成，异类时内层那一个生成的是未修改的程序本身，它在任何测试下都会“存活”。2026-12-04 源码 `src/` 的 3216 个里有 7 个这样的空操作变异体（5 个文件、7 行），另有 22 行的外层变异体被重复生成；因此 3216 个生成结果里只有 3188 个互不相同的文本（算上未修改的程序本身）。这些行都不在默认子集里。连续算术运算写成带括号的 `(a + b) + c` 或先存入中间变量，引擎才会分别变异；`core/importers/__init__.py` 的标识行读取上限即因此写成带括号的形式。因此“N 个变异体”是生成的个数，不等于互不相同的程序数。

括号只分开紧挨着的两层。`(a * b) / c / d` 的外层和中间层都从左括号开始，被替换的仍是外层：中间那个运算符没有自己的变异体，外层的变异体再重复一次。三步以上的连续运算逐步加括号（`((a * b) / c) / d`）或先存入中间变量。标签写的是遍历到的那个节点的运算符，改动的却可能是外层：`b * loss / (…)` 里标着“* -> /”的变异体把外层已有的 `/` 换成 `/`，得到的是与原程序逐字节相同的空操作，任何测试下都会“存活”，不要为它补测试；写成 `(b * loss) / (…)` 后两个运算符才各有自己的变异体。判定空操作的方法是比较变异后的源码与原源码的 `ast.unparse` 结果。

## 目录与数据边界

| 目录 | 职责与维护要求 |
|---|---|
| `src/autoxps/` | 产品实现；数据、科学计算、界面分层 |
| `tests/` | 回归测试；公共 CI 使用显式白名单 |
| `scripts/` | 开发、验收、打包和发布检查工具；输出写入 `build/` |
| `quality/` | 确定性完整质量门和公开测试清单；阈值不得放宽 |
| `autoxps_vamas/` | 内嵌上游解析器；保留 NOTICE 和修改说明 |
| `data/references*/` | 有来源的参考谱；相顺序、轴与强度约定不可随意改变 |
| `data/models/` | 本项目模型及元数据；权重与参考库/标签合同一起验证 |
| `docs/public/` | 可公开的格式、研究和验证范围说明 |

本机的 `data/knowledge/`、`data/assets/`、`data/datasets/`、`tests/data/`、`build/`、`dist/` 以及 `docs/notes/`、`docs/archive/`、`docs/audits/`、`docs/research/` 属于不上传的资源或维护资料。它们可以包含唯一的原始数据或恢复副本；“不上传”不等于允许删除。公开资料来源见[第三方声明](LICENSE-NOTICES.md)。

## 科学验收与冻结发行

`scripts/full_walkthrough.py` 与 `scripts/validate_ex506.py` 是完整维护环境中的科学检查入口，依赖未公开的输入。分别保留各自退出码，不把同源参考自检、人工比较或工程通过解释为独立准确率认证。历史结果及局限见[验证说明](docs/public/validation.md)。

现有 `scripts/build_release.py`、`AutoXPS.spec` 与 `scripts/finalize_dist.py` 面向本机完整资源包，要求知识库、品牌等资源。**公开源码尚未提供独立的无私有资源冻结发行流程。** 此处不提供会在干净克隆中失败的便携包构建承诺；可先按前文从 Python 启动。

维护本机发行时，必须使用全新候选和工作目录，核验许可证与资源、真实模型、导入数组，以及 ZIP 解压到新位置后的运行行为，再备份旧版本并替换。不可直接在正式目录改 DLL，不可公开上传包含教材、实验文件或品牌资产的本机 ZIP。新增公开发行流程需要单独的资源清单、许可复核和干净克隆验证。
