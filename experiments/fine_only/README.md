# 只用细头进行外部多倍率融合

固定 MR-TRACE 22k。主干使用 1×、8×、32× 及两轮 ATF，模型外部倍率为 1、2、4、8、16、32。这里的“细头”指在**每个**外部倍率的每个窗口中仅读取内部 1×。原序列与差分两路都遵守此约束，没有把旧三头的差分路作为额外信息。

## 对无标签观测推理

见 [fine_predict.py](fine_predict.py) 的 `fine_forward`、`packets`、`score`、`infer`。输入为有限实数 [T,C] 的 .npy 文件，列中不可含标签。先按[总说明](../README.md)配置固定模型代码和依赖，在仓库根执行。指定可信的本地模型权重及绝对路径。默认工作目录是 `results/snapshot`，以下指定独立目录。以 CUDA BF16 单窗推理，不需要导出三个检测头。程序保留已训练的全部参数，运行时跳过两个粗解码器。

```bash
mkdir -p /scratch/mr-predict
python -B experiments/run.py --workspace /scratch/mr-predict fine_predict /models/mr22000.pt /data/x.npy /scratch/mr-predict/score.npy --key joint:mean/logit:l4
python -B experiments/run.py --workspace /scratch/mr-predict fine_predict /models/mr22000.pt /data/x.npy /scratch/mr-predict/replay.npy --key robust:ptrim:level8 --scaled
```

第一条默认规则按开发集选择。第二条是用于解释旧方案的对照。`--scaled` 在每个窗每个点用 `inverse_softplus(softplus(z1)/3)` 代替细头 logit，3 来自完整观测下训练时的有效头数。这里仅支持完整观测规则时间轴，缺测需按原模型有效支撑重写缩放。`--key solo:mean` 可评估仅原序列的细头六倍率均值，`--key robust:logtrim:level8` 可复算直接细头网格回顾最高。不得对同一测试文件查标签选择命令。

### 处理顺序

1. 对每个倍率在完整时间轴上按块取通道均值，尾部按实际长度。原序列一路用块中心，另一路计算相邻块均值差，时钟取两个中心的中点。只有一个块时差分为零。
2. 各路各倍率以长度 2048、步长 512 滑窗，覆盖不到末点时追加右对齐尾窗。短序列按实长。调用模型原生逐窗归一化。`fine_forward` 复用三路 tokenizer、编码和 ATF，只请求细路逐点证据。
3. 对重叠的同倍率 logit 做算术平均。按上述时钟在原采样位置线性插值，端点外持平。使用 FP64 做缩放、时间对齐与融合。对于任意细头候选，`readout` 仅读取张量最后一维的第 0 列。
4. `solo:算子` 只融合原序列，定义见 [fusion_ops.pool](../fusion/fusion_ops.py)。`joint:原路算子/差分算子:双路规则` 分别融合两路，再按 [fusion_pair.combine](../fusion/fusion_pair.py) 使用整条序列上的中秩。`robust:原路估计量:幂均值规则` 固定差分路为六倍率证据均值，见 [fusion_balance](../fusion/fusion_balance.py)。概率截尾与对数截尾均逐时刻在倍率维删除最大和最小值后保留四个。中秩等于平均名次减 0.5 再除以 T。使用未来观测，适用于离线评测。
5. `joint:mean/logit:l4` 原路取 Softplus 平均，差分路先平均 logit 再取 Softplus，分别取时间中秩后等权四次幂平均再开四次方。`robust:ptrim:level8` 原路对四个保留值分别取概率后求均值。`robust:logtrim:level8` 对四个 Softplus 证据取 log1p，平均后 expm1 还原。两者对原路中秩和差分中秩用 2/3 与 1/3 权重，八次幂平均再开八次方。

## 不需要模型的复核

从仓库根运行。`fine_tables` 和 `fine_duration` 默认写 `results/tables`。如要保持归档原样，在模块名后加 `--out /scratch/newtables`，再向 `diagnosis_report` 传入 `--tables /scratch/newtables --output /scratch/diagnosis.html`。报告内相对链接按仓库内的 reports 位置编排。

```bash
python -B experiments/run.py audit
python -B experiments/run.py fine_tables
python -B experiments/run.py fine_duration
python -B experiments/run.py diagnosis_report
```

[汇总脚本](fine_tables.py)使用 12 条、7 来源开发数据，相对旧双路均方根求每个候选的文件增益与来源等权增益，最大化二者的较小值。并列时依次看最差剔除单一来源增益、文件增益、来源增益。正式集均值由 180 条等权，另按观测和标签指纹分 164 个簇，每簇仅首条重算敏感性结果。比较两组回顾最高值时成对抽取 164 个簇，保留簇内文件数，seed 17，重复 10,000 次，取 2.5% 和 97.5% 分位。该区间不校正筛选，不是删除粗头的单因素效应。`duration_sources.csv` 按点汇总，长事件为长度至少 512，取中间三分之一，空分母留空。

## 从模型与两视图缓存重新打分

在新的独立工作目录，先按[实验说明](../README.md)完成冻结 22k 的数据校验、GPU 视图和历史融合组。必须有 `fusion51/raw/{dev,eva}/{raw,increment}`、`fusion51/plan.json` 以及旧 raw、twin、pair、balance 等评分对照。缺少差分缓存时 `fine_sweep` 等待生产者。不要直接在只含 JSON 的快照上启动。以下沿用该说明中的 `run_trace_stage` 函数。

```bash
export FINE_CPUS=20
run_trace_stage fine_sweep
run_trace_stage fine_transfer
run_trace_stage fine_transfer_fast
run_trace_stage fine_verify
run_trace_stage fine_reader_check
run_trace_stage fine_official
run_trace_stage fine_tables
run_trace_stage fine_duration
```

| 入口 | 结果与检查 |
|---|---|
| [fine_sweep](fine_sweep.py) | `fine15/{dev,eva}`，16 + 16² × 13 + 12 × 24 = 3,632 个位置，包含历史控制项和等价排序。对两路仅取细头，另记差分路三个头的证据质量 |
| [fine_transfer](fine_transfer.py)、[fast](fine_transfer_fast.py) | `replay-*` 与 `calibration-*`，四种内部处理 × 七种外部规则，分别用分块和批量实现。两者共享读出数学定义，独立核验指标计算 |
| [fine_verify](fine_verify.py) | `verified.json`，独立实现时间拼接、中秩与四个代表方案，180 条均与批量结果核对。额外用官方 RangeAUC_volume_opt、250 阈值在 n × (period+1) 最小的 12 条正式序列复算 |
| [fine_reader_check](fine_reader_check.py) | `reader_check.json`，180 条文件两路缓存重放验分。另取三个开发片段 2591、2048、183 点，六倍率两路共 36 项，GPU 对比跳过粗解码器与完整前向取第 0 列。没有声称 180 条都再次做过删头 GPU 前向 |
| [fine_official](fine_official.py) | `official_check.json`，对同一组 12 条再核对开发选择、直接细头对数截尾、保留缩放概率截尾与保留缩放均值。两组抽查有交叉。12 条正式集抽查与 12 条开发集不同 |
| [fine_tables](fine_tables.py)、[fine_duration](fine_duration.py) | 仅需 NumPy 及公开实验记录。输出开发选择、所有候选、逐文件、分来源及持续异常诊断表 |

完整三头缓存由原模型实际前向产生，报告多数对照复用了这些缓存。评分不读取标签，评测、开发选择及固定误报预算分析需要标签。外部固定 5% 预算只供诊断，不属于部署阈值。
