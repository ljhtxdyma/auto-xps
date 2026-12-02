# 开源研究、采用决定与路线图

研究核验基线为 2026-10-02，适用当前 0.1.0 的参考谱混合模型。本说明提炼可公开的来源、推断和后续验收条件，不包含本机实验数据、截图或维护路径。

**已有实施是描述性精修诊断及其会话、界面和报告集成。** 下表其余建议不等于已经集成，也没有证明可提高本项目的组成准确率。每项改动应独立验证，不降低现有门槛或更换失败集。

## 代表工作与采用范围

| 主要来源 | 可核实内容与适用判断 | 本项目决定 |
|---|---|---|
| [xps-fitting-workbench 固定提交](https://github.com/angzeli/xps-fitting-workbench/tree/eec0cfe6ae2d8665cab2a9d005702495bc182aab) | 提供残差、参数界限和报告诊断；核验版本为 1.0.0rc1，顶层 MIT。软件自身用例不等于跨样品化学准确性证据 | 借鉴数值诊断和化学判断分开的设计，独立实现统计公式，不搬用经验通过阈值 |
| [lmfit 拟合文档](https://lmfit.github.io/lmfit-py/fitting.html)、[区间方法](https://lmfit.github.io/lmfit-py/confidence.html) | 已有依赖；提供求解状态、实际参数界限、相关性和固定参数重拟合方法 | 保持求解路径，记录实际界限；协方差和 profile 输出不能直接当成经过覆盖率验证的组分置信区间 |
| [lmfitxps 背景文档](https://lmfitxps.readthedocs.io/en/latest/backgrounds.html) | 展示 Shirley/Tougaard 背景及窗口边界问题；核验时 LICENSE 含不同来源条目，不能整包视作纯 MIT | 仅作为背景敏感性实验参考；避免对已有损失尾的参考谱重复扣除或叠加背景 |
| [KherveFitting](https://github.com/KherveFitting/KherveFitting)、[论文 DOI](https://doi.org/10.1002/sia.70032) | 约束、背景、多重态组和可视化的参考；论文许可和当前 GPL-3.0/商业代码许可应分开 | 借鉴交互及报告说明，不复制代码或直接替换当前参考谱模型 |
| [xpsdeeplearning](https://github.com/surfaceanalytics/xpsdeeplearning)、[论文 DOI](https://doi.org/10.1016/j.aca.2023.341433) | 参考谱合成、CNN 辅助分析；本项目已有方法与部分数据来源 | 下一步重点是来源独立留出及未知组分评估，同源合成成绩不能代替跨仪器效果 |
| [Shift-Invariant XPS 预印本](https://arxiv.org/abs/2603.05350) | STN 位移处理研究，所报聚合物官能团识别任务不同于过渡金属参考相定量 | 作为位移应力测试方向；未核实代码许可，不并入实现，不转述成相分数准确率 |
| [pynxtools-xps](https://fairmat-nfdi.github.io/pynxtools-xps/) | 厂商适配、样例和元数据映射；代码与具体样例的使用依据需分别核实 | 已用于格式研究；下一步优先严格 SPECS XY/SES TXT 小适配器，不引入完整框架 |
| [NeXus NXxps](https://manual.nexusformat.org/classes/applications/NXxps.html) | 原始测量、能量参照、传输修正与拟合信息的交换定义 | 作为可选交换层依据；缺字段不能伪造，通用 HDF5 不等于规范合规 |
| [xarray 对齐说明](https://docs.xarray.dev/en/stable/generated/xarray.align.html) | 命名坐标可表达独立谱区；自动对齐策略可能删点或补点 | 暂不迁移核心模型；若采用，逐点验证坐标和强度保持 |
| [RosettaSciIO](https://rosettasciio.readthedocs.io/en/stable/supported_formats/index.html)、[HyperSpy](https://hyperspy.org/hyperspy-doc/current/) | 导航维度与谱维分开、元数据保留和多格式生态 | 可作为未来独立消费端；支持显微格式不等于已经支持所有 XPS 原生容器 |
| [spym](https://github.com/rescipy-project/spym) | 主要面向扫描探针显微数据与 xarray accessor | 不引入；Omicron Scala SPM 不能代称 Scienta SES XPS |
| [yadg](https://github.com/dgbowl/yadg/releases/tag/7.0.1) | 来源、软件和带类型的不确定度记录结构 | 借鉴来源记录设计；原文件身份、样本身份和测量不确定度分开，固定数值假设不自动继承 |

这些是针对本项目瓶颈的代表性来源，不是穷尽生态。没有运行所有上游测试、所有仪器版本或新网络训练。软件免费、论文开放获取、项目顶层许可证和样例数据授权是不同事实；引入文件前仍须逐项复核。[当前来源声明](../../LICENSE-NOTICES.md)

## 已采用：残差与边界诊断

精修完成后只在实际测量窗口计算峰高归一 RMSE、相邻切片分别去均值的 Pearson 相关和标准 Durbin–Watson。对零、常数及数值可忽略残差明确区分“未定义”，避免用理想值代替缺失信息；通过稳定缩放处理极端幅度。

位移、附加 FWHM、幅度和背景参数记录实际上下界、接近方向与容差。触界不自动意味着错误，零附加展宽或零背景可以有效。会话保存诊断当时的值，旧结果没有诊断时不补造；Excel 与界面消费相同说明。[公式与合同](../fit-diagnostics.md)

这是公共统计定义的独立实现，无新增第三方运行依赖；不改变模型目标、权重或科学通过阈值。插值、归一化和未知测量噪声使这些残差统计不能直接解释成独立计数的显著性检验。

## 已采用（部分）：参考库几何可辨识性

相名匹配到已发布参考库（Co2p/Cu2p/Fe2p）时，分析说明附上参考谱矩阵的秩、条件数、最相似参考对和最弱相系数方向（最小奇异值的左奇异向量）。这些量只描述参考谱本身的几何性质，在完整参考网格上计算，不含幅度、背景、位移或宽度扰动，也没有通过阈值；不改变模型、权重或分数。诊断无法生成时只缺这一段说明，不影响结果展示与报告。

本机实测中它解释了 Fe 2p 纯相标样被拆成氧化物混合物的现象：Fe3O4 与 FeO 参考谱相关 0.988，Fe 库条件数 52（Co 18、Cu 11），三种 Fe 氧化物的比例在现有参考谱下无法由谱形唯一确定。这是路线图第 3 项的几何部分；实测窗口内的敏感方向和三个线性依赖模板的验收仍未完成。

## 后续路线图与完成标准

| 顺序 | 改进 | 验收依据 |
|---|---|---|
| 1 | 严格 SPECS XY、Scienta SES TXT 适配 | 有来源且可合法使用的真实样例；逐扫描轴、单位、完整数组一致；坏行拒绝；同名/不等长区域不丢失；会话和发行入口往返 |
| 2 | 来源与处理记录 | 原文件 SHA-256/字节数、解析器选项和变换链；同路径改写可发现；旧会话不伪造历史哈希；哈希不充当样本身份 |
| 3 | 参考混合可辨识性 | 实测窗口内考虑幅度、背景、位移与宽度敏感方向；报告秩和弱方向；三个线性依赖模板也能检出，不只看两两相似。几何部分（完整参考网格上的秩、条件数、弱方向）已采用，见上节 |
| 4 | 背景和参考库敏感性 | 观测与参考一致处理，改变窗口和背景独立比较；保留失败案例，不事后挑最接近人工结果的模型 |
| 5 | 多起点与区间实验 | 限定预算、可取消，保留所有成功解及目标函数；区间单独做覆盖率验证，不使用 MC-Dropout 标准差替代 |
| 6 | 可选 NXxps 交换 | 固定规范版本，明确缺失字段，逐区域数组不丢失，规范校验与独立消费端读回分别通过 |
| 7 | 独立公开冻结发行 | 无私有知识库/品牌仍有清晰功能状态；资源和许可白名单；从干净源码构建，解压到新目录验证 |

科研评估应分开衡量峰位/强度偏差、随机误差、重叠程度和噪声条件；这借鉴 [NIST XPS 标准测试数据研究](https://www.nist.gov/publications/standard-test-data-estimating-peak-parameter-errors-x-ray-photoelectron-spectroscopy)的实验分层思想，并不表示本项目已运行其全部数据。

训练/测试应按原始样本、参考来源或仪器分组，再生成增强谱。仅随机切分同源合成行可能高估泛化能力；这是依据[分组验证原则](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)提出的下一步建议，不是新模型结果。

模型选择及人工复核还可参照 [Major 等 XPS 曲线拟合指南](https://doi.org/10.1116/6.0000377)和 [Biesinger 等过渡金属多重态研究](https://doi.org/10.1016/j.apsusc.2010.10.051)。这些文献支持物理约束和适用范围意识，不为本项目提供通用数值通过阈值。[当前科学限制](validation.md)

