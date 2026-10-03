# 许可与第三方声明

## AutoXPS 本体与公开范围

自有代码采用 Apache License 2.0。Copyright 2026 AutoXPS authors。许可全文见根目录 [LICENSE](LICENSE)。这项声明不重新授权用户资料、第三方数据、模型来源之外的权重、运行依赖或品牌素材。

公开范围由 `publication.toml` 明确列出。私有教材 `data/knowledge/`、品牌资产 `data/assets/`、训练 HDF5 `data/datasets/`、现有 `tests/data/` 实验夹具、完整本机发行物及维护证据不随公开仓库分发。它们在本机存在，不表示有通用公开再分发授权。

## 内嵌或参考的第三方内容

| 位置 | 来源及许可依据 | 分发与修改说明 |
|---|---|---|
| `autoxps_vamas/` | [surfaceanalytics/xpsdeeplearning](https://github.com/surfaceanalytics/xpsdeeplearning)，Apache-2.0 | VAMAS 解析器内嵌并包含本项目维护修复；保留目录内 NOTICE |
| `src/autoxps/core/importers/kratos_dset_schema.py` | Matthias Richter / [Yohko/importtool](https://github.com/Yohko/importtool/tree/5b2f66081666fbfcbecaee0d7c3de1dc8d9b208e)，LGPL-2.1 | 字段定义子集保留独立 LGPL 归属；同目录保存可读源码、`kratos_dset_NOTICE.txt` 和 `kratos_dset_LGPL-2.1.txt`。其他 DSET 解析流程独立实现；不重新贴 Apache 标头 |
| `src/autoxps/core/importers/phi*.py` 的格式依据 | [FAIRmat-NFDI/pynxtools-xps](https://github.com/FAIRmat-NFDI/pynxtools-xps/tree/44cad6c99c18bace753984f9009451a993784117)，上游 Apache-2.0 | 根据字段和实际字节独立组织轻量解析器；未将上游完整框架作为运行依赖 |
| `data/references/`、`data/references-cu2p/`、`data/references-fe2p/` 中 10 个参考谱 | [xpsdeeplearning 固定来源](https://github.com/surfaceanalytics/xpsdeeplearning/tree/316df462330f7d858032ea68e7254d0097288a83/src/xpsdeeplearning/data/references)，依据上游仓库 Apache-2.0 声明 | 公开前逐文件字节核对一致，各目录保留 NOTICE；没有额外宣称独立的数据许可或计量认证。文献：Pielsticker 等，Analytica Chimica Acta 1271 (2023), 341433 |
| `src/autoxps/sim/backends/` 的物理与数值方案 | [surfaceanalytics/inelasticscattering](https://github.com/surfaceanalytics/inelasticscattering)，MIT，Mark Greiner | 气相散射迭代卷积与气体损失峰表按同一物理重实现，未逐行复制 |

原有本地 PHI、DSET、Thermo 等验证样例均未纳入公共 `tests/data/`。上述来源说明不表示这些夹具已随仓库分发，也不替其原始权利人授予新的数据许可。

## 模型产物

`data/models/` 中三个 `best.pt` 与对应 `best.json` 是本项目训练产物，不是上游预训练权重。使用时必须保留各自相顺序、参考库与标签基准；详细说明见[模型来源](data/models/NOTICE)。现有元数据没有完整训练数据指纹，不能据此保证训练可完全重现。模型的分析能力和科学适用性仍受[验证限制](docs/public/validation.md)约束。

## 研究与未复制代码

KherveFitting 当前为 GPL-3.0 / 商业双许可；本仓库未复制其代码，Kfitting/Avantage 解析基于文件结构独立实现。对其他拟合、导入、可视化与交换库的研究，也不表示已并入其实现。已采用与后续建议见[公开研究说明](docs/public/open-source.md)。

PySide6/Qt、PyTorch、SciPy 等运行依赖分别适用其许可证和第三方声明；冻结包中不能把所有依赖统称为 AutoXPS 的 Apache-2.0 代码。制作新的公开二进制发行包时，应重新核对实际包内代码、数据、声明及许可证义务。

新增外部内容须固定来源提交，逐文件核对许可，并保留版权与修改说明。论文可读、软件免费、仓库首页有许可标签均不能代替具体文件的分发依据。
