# 精修诊断的数据合同与维护

实现日期：2026-10-02。研究依据见[采用决策](public/open-source.md)。

## 范围

`core/fit_diagnostics.py` 的不可变 `FitDiagnostics` 是描述性结果。`fit/refine.py` 在优化器返回、模型与 R² 已计算后附加此结果。输入为 `(model_full - y_norm)[mask]`；`mask` 是实际测量窗口，至少 50 个拟合网格点。不得使用 CNN 的输入谱、加了显示偏移的残差或补零区间。

`residual_rmse` 是峰高归一残差的均方根。`residual_lag1` 是 `r[:-1]` 与 `r[1:]` 分别去均值后的 Pearson 相关。`durbin_watson` 是 `sum(diff(r)**2) / sum(r**2)`，其分母不去均值。稳定缩放避免平方溢出；中心化避免近常数偏置的消去误差。重采样、测量合并和未知强度处理使这些指标不能直接解释为独立 Poisson 计数的显著性检验。

最大绝对归一残差不大于 `1e-12` 时，两个序列指标记 `None`；不足两点 DW 也未定义，Pearson 还要求两个切片都有变化。非零常数残差 DW 为 0，相关未定义。界面显示“未定义”，Excel 对应数值格为空；不填 0 或 DW=2。该阈值是数值语义，非仪器检出限。

`ParameterBoundHit` 保存 `parameter/side/value/lower/upper/tolerance`；只有 `shift_eV/sigma_eV/amplitude/bg0/bg1` 五个直接连续参数，排除表达式和相系数。容差为实际范围的 `1e-4`，按 `value - lower <= tolerance` 或 `upper - value <= tolerance` 判接近界限；直接比较距离，避免窄区间端点加容差时向外舍入。历史 `sigma_eV` 实际含义仍为 FWHM。零 FWHM 或零背景不自动触发失败。

## 持久化与显示

`RefineResult.diagnostics` 尾部默认 `None`，不会破坏旧构造调用。会话 V2 内将它作为显式可选字段；诊断自身版本为 1。缺字段或 null 读成 None，再保存无诊断旧结果时省略该字段。新版本可读旧会话；旧程序严格拒绝新键，不能承诺反向可读。

读取和保存都走严格校验：未知/缺失字段、非法版本、bool 冒充数值、非有限/越界指标、重复参数、错误容差、没有接近所记录边界的参数均拒绝。位移/FWHM 边界记录必须与精修结果相同；零残差、零 DW、不足点数与相关指标不能自相矛盾。无效保存先失败，原有会话文件保持原样。

`core/results.py` 生成统一说明；现有 GUI 直接消费 `analysis_notes()`。单区与整合 Excel 的“诊断”表保存相同文本和独立数值列。原有分数、曲线、校准与 Summary 位置合同保持；新工作表名与用户区域名冲突时只重命名数据工作表，不覆盖诊断。

## 核验入口

- `tests/test_fit_diagnostics.py`：解析公式、退化输入、数值稳定性、窗口 mask、实际参数界限、精修集成。
- `tests/test_diagnostic_session.py`：往返、历史缺字段、坏数据与矛盾、原子保存。
- `tests/test_diagnostic_presentation.py`：界面共享说明、实际工作簿数值/空值、同名工作表、仅精修/无结果路径。
- 现有 refine、numerical stability、retry、fraction basis、workspace、report calibration 回归全部继续运行。

全部实现后运行 `quality/check.cmd`；统计通过不代表科学准确率。公开测试与完整本机验收的区别、历史科学失败及未公开输入见[验证范围](public/validation.md)。
