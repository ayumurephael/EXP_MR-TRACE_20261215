# MR-TRACE 冻结推理实验代码

这里整理了 TRACE 与 MR-TRACE 的 16k–24k 权重评测、固定 MR 22k 的视图实验和两级融合实验。历史记录保留了对照和负结果。用这些结果比较读出时，请区分开发集选择、正式集回顾最高值，以及同一公式在几个网格里的重复位置。后续的细尺度专项实验另见 `fine_only/`，未混入旧网格。

## 只用公开回执复核

从仓库根执行。只需要 Python 3.10 及以上和 NumPy。Windows 终端建议启用 UTF-8。应保留 Python 的断言检查。

```bash
python -m pip install -r experiments/requirements-audit.txt
python -B experiments/run.py --list
python -B experiments/run.py audit
```

`audit` 只读。它检查迁移文件的 SHA-256，按 `disjoint.json` 对齐 12 条开发序列和 180 条正式序列，检查组签名、文件名、来源和跨组重复对照，重算开发选择与各候选五项统计。对比项为正式集文件均值、相对增益、Exathlon 均值、其他来源均值、按观测与标签去重均值，以及各候选的胜负数、最佳方案逐文件值。旧表包含 6,312 个网格位置，去掉完全相同的键后有 6,280 个键，仍有排序等价项。预期开发选择 `delta4/evidence/logit` 的正式均值约 0.492295，正式集回顾最高 `balance/ptrim/level8` 约 0.501884。此命令聚合已算好的逐序列 VUS-PR，重新从时间序列计算指标还需要下述模型和数据。

运行器把工作目录切换到 `results/snapshot`，相对路径均从该目录算起。其他工作目录用 `--workspace` 指定，写在模块名之前。`--list` 列出脚本和库，两者都有，库的入口见下表。各目录下的模块通过原文件名导入，新增文件请避免重名。子进程继承相同搜索路径。

| 目录 | 职责 | 阅读顺序和产物 |
|---|---|---|
| `core/` | 数据、检测和指标 | `base` 管理目录和摘要，`detector` 计算六倍率分数，`metric_tiles`、`intervals`、`vusgrid` 负责分块评分 |
| `benchmark/` | 权重、基准及协议 | `prepare22` 只准备 MR 22k。`export`、`a100`、`grade` 运行完整 TSB。`paper_eval` 和 `rca_run` 负责另两类协议 |
| `views/` | 输入与上下文实验 | `study50`、`gpu50`、`iterate50` 生成 `analysis50/`。`explore` 保留了早期多权重探索，勿将其与固定 22k 混算 |
| `fusion/` | 内部头、外部倍率、两路融合 | `branch_dump` 导出逐窗头，`fusion_ops` 定义内外算子，`fusion_eval` 等逐文件评价，`fusion_summary` 聚合 `fusion51/` |
| `diagnostics/` | 解释误报与持续事件 | `head_probe`、`ablate50`、`external50`、`explain50`、`fc50`、`ex50`、`persistence`、`balance_events` |
| `checks/` | 正确性检查 | `audit` 复核公开 JSON。`fusion_check`、`fusion_joint_check`、`balance_check` 需要数据和分数缓存。`verify_grid_layout` 是模拟布局测试，不产生实验成绩 |
| `reports/` | 历史页面及可视化 | `report` 组合基准和探索页，`page50`、`fusion_show`、`balance_public` 组织研究记录，`templates/` 为案例前端源文件 |

## 重建历史页面

请使用归档的副本进行写操作。`report` 在工作目录写两个 HTML，并重新生成 `fusion51/status.json` 与 `dev-selection.json`。`study` 只生成研究页及上述汇总。页面的历史叙述对应这份快照。新数据需要重写对应描述。

```bash
python -B experiments/run.py --workspace /scratch/trace-summary report
python -B experiments/run.py --workspace /scratch/trace-summary study
```

可以只有 JSON。缺少全长原始曲线时，基准页不显示逐点浏览器，Exathlon 专题保留逐事件与各阶段计数并标示曲线缺失。完整恢复需要旧案例的 `case_assets/reference.json` 及资源，或 `references/failure-analysis/assets/` 与 `references/failure-analysis/diagnostics/`。TSB 和论文协议各自的分数放在 `<协议>/<模型>/<步数>/viewer/<文件主名>.npy`，TimeRCD 对照曲线放在 `references/cases/timercd/<文件主名>.npz`。公式排版可另行放置 `mathlib/`。未随代码分发授权数据、原始曲线、模型权重或运行节点配置。

## 从原始数据重新前向

计算脚本按 Linux、CUDA、文件锁和多进程 fork 设计，建议使用 Python 3.11。使用完整模型仓库及其 `pyproject.toml` 依赖，包括 `benchmarks`、`author` 和工业数据所需的 `industrial`。模型包名为 `shifted_attention`。检查导入来自目标提交，不要同时向 Python 搜索路径添加多个同名模型包。

| 对象 | 版本或位置 |
|---|---|
| 推理代码 | [Multi-resolution-TRACE 固定提交](https://github.com/ayumurephael/Multi-resolution-TRACE/tree/47e9113f2542b8f3daed7d3c48f0efb257df9d87)，同时支持 TRACE |
| TRACE 训练提交 | `aaf1f755388514304378f97e0ef1f16b42a48daf` |
| MR 22k 原始 checkpoint SHA-256 | `77f8366636d4fe1bbdd8793d6da8eaa452024fd3c6c031836cba9b5223c77e4a` |
| 历史 TSAD 导出 SHA-256 | `244104af9e87f2e1dccc80f879e7507cf8a7548833813e2e5515b139a5f426d8`，新导出由清单记录实际摘要 |
| TSB 和 TimeRCD 评分源码 | `303dffbfc11612995b17b06633f8c9d0ea0e38e5`、`768bb4e2b019280bd47eb116ef976ca1b8360b0f`，由模型仓库 `shifted_attention/evaluation/assets.py` 及锁文件核验 |
| `MRTRACE_DATA` | 默认工作目录的 `benchmarks/`。准备 `TSB-AD-M/*.csv` 以及 `source-verified/TSB`、`source-verified/TimeRCD`，保持模型仓库的目录结构 |
| `MRTRACE_CHECKPOINTS` | 默认工作目录的 `checkpoints/`，下面为 `mr/step-022000.pt` 等完整训练权重。只使用受信任的文件 |
| `RESEARCH_PLATFORM` | RCA 另需的本地平台根。包括 `protocols/real`、`data/benchmarks`、`data/extended/{slrca,sparce,aerca}` 及 `code/extensions`。扩展评分代码摘要由 `rca_run` 核对 |

从 `results/snapshot` 只复制 `dev.json`、`eva.json`、`disjoint.json` 和 `persistence.json` 到新的工作目录。前三份固定输入清单，最后一份只供汇总时识别重复观测及标签。需要论文协议时还要复制 `paper_assets/registry.json`。不要把旧的状态、锁、评分表混入新运行。用绝对路径配置环境变量。以下命令从仓库根执行。

```bash
export JOB=/scratch/mr22
export MRTRACE_DATA=/scratch/benchmarks
export MRTRACE_CHECKPOINTS=/scratch/checkpoints
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TRACE_AUX=1
mkdir -p "$JOB"
cp results/snapshot/{dev,eva,disjoint,persistence}.json "$JOB/"
run_trace_stage() { python -B experiments/run.py --workspace "$JOB" "$@"; }

run_trace_stage prepare22 export
run_trace_stage prepare22 infer
run_trace_stage prepare22 grade --workers 9
```

`prepare22` 调用原始导出、预测与评分函数，只排 MR 22k，供快速复算固定权重实验。若已有经过核验的 `weights/mr22000.pt` 与配套 `.json`，可从 infer 开始。`tuning/mr/22000/scores` 是开发分数，`tsb/mr/22000/scores` 是正式分数。每份 NPZ 包含六条倍率 logit、完整 score 和权重/输入摘要。先对原序列创建倍率 1、2、4、8、16、32 的视图，每个视图再切 2048 点窗口、步长 512。内部三个头在各窗口内读出，外部六倍率在原时间轴对齐后合并。

### 视图实验

```bash
run_trace_stage study50 classic
run_trace_stage study50 advanced
run_trace_stage study50 texture
run_trace_stage gpu50 &
gpu_pid=$!
run_trace_stage iterate50 dev
wait "$gpu_pid"
run_trace_stage iterate50 independent
run_trace_stage iterate50 lock
run_trace_stage iterate50 release
```

`gpu50` 先生成开发视图，再等待 `iterate50 dev` 写出 `analysis50/lock.json`，因此两者必须并行。后者按开发结果选择视图和组合，`independent` 与 `lock` 按冻结图分别复算。`analysis50/verified-lock.json` 是后续增量对照的前置文件。`rescue50`、`forward50`、`lasting_eval50`、`safeview50` 是独立附加组，按各自锁和回执解释。涉及时间排序时，同分使用各脚本定义的中秩。不要以测试文件名、标签或单文件最优规则选择部署策略。

### 两级融合及交叉验证

```bash
run_trace_stage branch_dump smoke
run_trace_stage branch_dump
run_trace_stage fusion_eval
run_trace_stage fusion_extra
run_trace_stage fusion_joint
run_trace_stage fusion_order
run_trace_stage fusion_balance
run_trace_stage fusion_cross
run_trace_stage fusion_check
run_trace_stage fusion_joint_check
run_trace_stage balance_check
run_trace_stage balance_events
run_trace_stage summarize_grid
run_trace_stage replay_readout
run_trace_stage frozen_fusion
```

`branch_dump` 在 `fusion51/raw/{dev,eva}/{raw,increment}` 写内部头缓存，校验原均值前向回放误差不超过 `1e-6`。它保留了模型内部特征交互。更改读出仅影响分数组合。`fusion_eval` 产生 outer、raw 和 twin，`fusion_extra` 产生 extra 和 pair。joint、order、balance、cross 依次复用对照。各组按 `fusion51/scores/<组>/<划分>/*.json` 保存，balance 单列 `fusion51/balance-scores/<划分>/*.json`。`summarize_grid` 拒绝缺失回执，生成本机 `live.json` 后调用原汇总算法。`replay_readout.infer(reader, x, key)` 是单条无标签接口，reader 为 `branch_dump.BranchReader`，x 为有限值 `[T,C]`，key 对应 `status.json` 中的三元组。`frozen_fusion` 在原推理缓存上校验两个候选的 360 条输出摘要。

### 完整权重扫描和其他协议

如需从头运行全部 18 份权重，改用独立工作目录，准备 `mr` 和 `trace` 各自 16k 至 24k 每千步一份的完整 checkpoint。`export`、`a100` 和两个队列都可能持续等待缺失输入。仅算一份时请用 `prepare22`。以下示例沿用前面的 shell 函数，开始前应重新设置 `JOB`。

```bash
run_trace_stage export
run_trace_stage a100 verify
run_trace_stage a100 infer
run_trace_stage a100 grade
run_trace_stage ablate50
run_trace_stage verify50
run_trace_stage queue_paper predict
run_trace_stage queue_paper score
run_trace_stage queue_root
```

完整队列的开发缓存只默认生成 MR 16k，研究 22k 时还需对同一工作目录执行 `prepare22 infer`。`paper_eval` 按 TimeRCD 口径计算 68 条后缀，先在每个数据源内平均，再等权汇总五个来源。`rca_run` 负责 core、SLRCA、SPARCE 和 AERCA 的面板。TSB-AD-M 仍以完整 180 条序列等权。不要跨协议合并数值。

## 迁移说明

[文件对照清单](catalog.tsv) 逐项记录原相对路径、新相对路径、原始和当前 SHA-256。按文件名解析旧的跨脚本导入和摘要，未改的文件保留原字节。`paper_assets/intervals.py`、`paper_assets/metric_tiles.py` 与同名根文件逐字节相同，统一使用 `core/` 副本。`collect` 仅保留本地候选、曲线索引和数量统计。原有 SSH 桥、传输、远程进程跟踪、浏览器驱动和机器专属启动器不随归档分发。`run.py`、`checks/audit.py`、`benchmark/prepare22.py` 和 `fusion/summarize_grid.py` 是新增入口。迁移改变了部分代码摘要，旧回执只能按原始签名读取，新运行必须重新生成签名和缓存。部署路径、图表资源和本地进度来源的调整未改动候选数学定义。离线回执复核无法替代从原始权重重新前向。
