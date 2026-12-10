# 功能地图

当前入口：打开数据 → 左侧样本/区域导航 → 分析当前或分析全部 → 查看相分数、化学态候选与处理记录 → 导出。源码分发边界和科学限制见[验证范围](public/validation.md)，具体厂商布局见[格式说明](public/formats.md)。

| 能力 | 实现 | 当前语义 |
|---|---|---|
| CSV/TXT/DAT/ASC | core/importers/text.py | 两列谱，升序结合能，有限非负计数 |
| PHI MultiPak ASCII 谱图导出 | core/importers/text.py | 按结构识别：文字表头、声明列数的计数行、其后的两列数值行；区域名作谱名；导出不含采集参数，导入时提示强度单位、光源能量和通能未知；报告表格仍拒绝 |
| KherveFitting JSON | core/importers/kfitting.py | 独立适配；数字样本行与规范轨道支持，歧义分组提示；不导入其拟合代码 |
| Avantage XLSX/XLSM | core/importers/avantage.py | 已验证单谱 BE/eV 布局，保留 Counts/CPS；拒绝未知轴、坏行和额外通道 |
| Thermo VGD/VGX | core/importers/vgd.py | VGD 单谱原生数据；VGX 收集同目录树全部 VGD，未解析工程成员引用 |
| VAMAS | core/importers/vamas.py、autoxps_vamas | VMS/VAMAS/NPL 及已识别标准标识的文本；NORM/MAP REGULAR，保留光源和精确 MAP 坐标 |
| PHI SPE/PRO | core/importers/phi.py、phi_binary.py、phi_header.py | 已验证原生谱、多区域、循环和位置逐条保留；处理后未知维度拒绝，端点歧义显示提示 |
| Kratos Vision DSET | core/importers/kratos_dset*.py | 已验证 major 2 普通谱容器；保留原计数及 TF 元数据，分组待确认；不代表所有岛津型号 |
| 混合目录与导入诊断 | core/importers/reporting.py、gui/workspace.py | 逐文件导入；成功、失败、跳过和警告明示；旧会话恢复保留诊断与真实来源 |
| 来源指纹 | core/provenance.py、core/importers/__init__.py、report/xlsx.py | 导入时记录原文件 SHA-256 与字节数；恢复会话时提示同路径文件已被改写；会话和 Excel 保留；不参与样本身份 |
| 变换链记录 | core/processing.py、gui/workers.py | 每条结果记下解析器名称与标量选项、模型网格、实测窗口、重采样峰高、采样次数和精修设置，界面、Excel 与报告写出同一段说明；恢复会话时逐项核对，不一致拒绝恢复；只描述过程，不参与计算，旧结果不补写 |
| 参考组分估计 | ml/、fit/ | Co2p/Cu2p/Fe2p；CNN 采样标准差与精修结果分列，不称原子/质量分数 |
| 可辨识性诊断 | core/identifiability.py | 已发布参考库的秩、条件数、最相似参考对和最弱相系数方向，随分析说明显示；描述性指标，没有通过阈值，不改变模型或分数 |
| 精修数值诊断 | core/fit_diagnostics.py、core/results.py | 实测窗口 RMSE、相邻残差相关、DW、实际参数边界；描述性信息，不作为化学通过判据；会话和 Excel 保留 |
| 化学态候选 | identify/、knowledge/textbook.py | 需要未公开的私有知识库；公开源码中入口仍存在，点击会报缺文件。完整资源环境下只对芯能级区域归属，缺测或主峰与计数噪声不可分时保留候选并标证据不足，充分反证可否决；规则评分不是概率 |
| 样本搜索与状态 | gui/navigation.py | 同名区域按对象身份区分，支持来源搜索与状态提示 |
| 分析队列 | gui/main_window.py、workers.py | 当前/全部分开，进度与取消可见，上一线程 finished 后推进 |
| 显示处理 | gui/canvas.py | 平滑、归一、分量、残差与叠加；不改原始数据 |
| 能量校准 | core/context.py | 按样本保存；显式 0 与未设置不同 |
| 完整会话 | core/session.py、_session_codec.py、gui/workspace.py | 嵌入谱、结果、来源和显示现场，原子写入；兼容早期来源列表 |
| 报告与图数据 | report/xlsx.py、gui/main_window.py | 全部已分析区域及化学态候选；PNG、CSV、Excel 共用尺度和校准 |
| 仿真与训练 | sim/、ml/train.py、cli.py | 开发入口，不是 GUI 中的自动再训练 |
| NAP 条件评估 | sim/backends/nap.py、cli.py | 给定气体条件的解析估计（平均自由程、单程散射占比，截面取自 inelasticscattering），不等于已实现实测散射反演校正；附带的损失曲线只取上游高斯带的一部分，只作形状预览，界面分析和训练增强不使用 |
| 清点与发行 | scripts/audit_workspace.py、build_release.py | 文件清单与指纹；隔离 PATH 的全新冻结候选 |
| 程序内使用指南 | gui/guide.py、gui/main_window.py | 菜单“帮助 → 使用指南”（F1）在窗口内阅读公开的使用指南和它链接到的文档；冻结发行包随附这些文档，安装里没有文档时提示没有随当前安装分发 |

## 上游关系

- xpsdeeplearning：参考数据、CNN/仿真方法与内嵌 VAMAS 解析器；内嵌修改及数据来源必须保留 NOTICE。
- inelasticscattering：借鉴气相散射物理与参数，并独立实现相应计算；训练增强用的气体损失峰表、真空激发公式和 NAP 评估的气体截面取自固定提交，来源与 MIT 许可声明保留在[来源声明](../LICENSE-NOTICES.md)。
- KherveFitting：文件结构和交互参考；当前未复制其 GPL 代码。
- pynxtools-xps / vgd_reader：借鉴厂商格式结构与元数据，使用固定来源真实样例及独立逐点对照。
- Igor importtool：DSET 字段 schema 按 LGPL-2.1 明确隔离，源码、NOTICE 与全文许可随包提供。

完整许可证和数据限制见[来源声明](../LICENSE-NOTICES.md)。新调研项目的采用范围、许可差异与后续验收见[研究与路线图](public/open-source.md)，不能将“已调研”写为“已集成”。诊断的精确定义与持久化合同见[维护说明](fit-diagnostics.md)。
