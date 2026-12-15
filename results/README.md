# 结果位置与统计口径

所有 CSV 中的 VUS-PR 和覆盖率为 0–1 数值，差值乘 100 得到百分点。`budget` 是正常点误报百分数。空白比率表示该来源没有相应分母。逐点分数文件在旧汇总中引用的相对路径指向计算缓存，并非仓库内的下载链接。

| 路径 | 内容 |
|---|---|
| `snapshot/dev.json`、`eva.json`、`disjoint.json` | 开发 12 条，正式 180 条，文件、数据摘要和来源 |
| `snapshot/tsb`、`timercd`、`rca` | 两种模型每千步一次，16k 至 24k 共 18 份权重 × 3 类协议。TimeRCD 协议后缀与全长度 TSB 分开计算。`paper_assets/registry.json` 已将作者结果路径替换为相对路径 |
| `snapshot/analysis50`、`explore`、`fc50.json`、`ex50.json`、`persistence.json` | 输入视图、独立复核、早期分析、事件及重复样本诊断。进度文件是运行时历史记录 |
| `snapshot/fusion51` | 原分数融合组，包括 9 组 × 192 份文件级记录、完整汇总、开发选择、控制、原始权重探针 |
| `snapshot/fine15` | 3,632 个直接细头位置、两套 28 项对照复算、独立指标与单头 CUDA 对比，见[细头代码](../experiments/fine_only/README.md) |
| `../diagnostics/atf` 与 `../diagnostics/gradient` | 真实模型干预、合成信号、局部梯度及末层分解的原始统计，与对应代码共同维护 |

## 可直接分析的表格

- [summary.json](tables/summary.json) 包含 3 个子网格的回顾最高、开发选择、增量侧头贡献、复核误差和两次回顾最高的配对簇重采样区间。旧网格与细头网格最高值的差为 −0.09315 个百分点，描述性区间约 [−0.3551, +0.0932]。两套外部公式不同，区间没有筛选校正。
- [legacy_grid.csv](tables/legacy_grid.csv) 把原 6,312 个位置按相同键合成 6,280 条。[fine_grid.csv](tables/fine_grid.csv) 给出全部 3,632 条直接细头结果。二者的 `diff_native` 均以原三头原序列六倍率均值为基线。`win` 与 `loss` 排除差值绝对值不超过 10⁻¹⁰ 的平局。
- [outer.csv](tables/outer.csv) 对应 16 个原路外部算子。[scale_controls.csv](tables/scale_controls.csv) 中 `native` 是三头，`fine` 是直接细头，`matched` 在窗内保留系数，`late` 在重叠窗和时间对齐后保留系数，`matched_mae` 是与原三头的逐文件 VUS-PR 平均绝对差。
- [series.csv](tables/series.csv) 和 [sources.csv](tables/sources.csv) 的 `native`、`fine` 为原路六倍率均值，`balanced` 为直接细头等强度，`best_joint`、`best_fine` 和 `dev_choice` 分别对应摘要中的双路组合网格回顾最高、全细头网格回顾最高和开发选择。`*_ptrim` 是双路概率截尾八次幂，`native_logtrim` 为原三头的对数截尾对照。`cluster` 按矩阵与标签摘要标识相同观测和标签的组。
- [duration.csv](tables/duration.csv) 和 [duration_sources.csv](tables/duration_sources.csv) 分别记录全体与分来源的长事件中段覆盖、短事件覆盖和仅命中边缘的事件数。持续诊断只统计已实际复算的候选，未为其余网格补造事件指标。
- [viewer_fingerprints.tsv](tables/viewer_fingerprints.tsv) 是历史可视化缓存的 676 个输出摘要。顺序独立于正式评测，不能据此还原原始观测。
