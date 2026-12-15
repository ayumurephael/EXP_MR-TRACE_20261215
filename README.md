# MR-TRACE 冻结推理与结构诊断

固定 **Multi-resolution TRACE · 22k**，在 TSB-AD-M 的 180 条多变量序列上比较读出和外部多倍率融合。另归档 TRACE 与 MR-TRACE 在 16k–24k 的权重评测、输入视图、两级融合与失败案例。这里提供实验代码、逐文件评测记录、结构干预与改进原型。没有训练新模型。

**结论**　保留三路编码和两轮 ATF，仅执行细尺度检测头，在窗口合并前保留原来三头的 1/3 证据缩放，几乎完全复现原三头分数。直接读出细头与保留缩放需要分开比较。

| 相同 22k 权重下的读出和外部处理 | VUS-PR ↑ | 解释 |
|---|---:|---|
| 三头，原序列六倍率证据均值 | 47.3942% | 原始报告基准 |
| 只读 1×，原序列六倍率证据均值 | 47.3415% | 只换内部读出 |
| 只读 1×，原序列六倍率等强度 | 47.8066% | 单路回顾最高 |
| 只读 1×，原序列与差分双路 | **49.2197%** | 本次按开发集规则选择 |
| 历史融合网格的开发选择 | 49.2295% | 原网格对照 |
| 只读 1×，双路对数截尾 | 50.0952% | 3,632 个直接细头位置的回顾最高 |
| 三头，双路概率截尾 | 50.188370% | 历史网格回顾最高 |
| 只读 1×，窗内保留 1/3，双路概率截尾 | 50.188380% | 同一历史公式的机制对照，与三头持平 |

**解释限制**　12 条开发序列和 180 条正式序列分开。正式序列参与既往研究、权重比较和本次回顾。表中超过 50% 的记录不可作为独立留出成绩。固定误报预算仅为事后诊断。保留缩放的概率截尾在 5% 正常点误报预算下将 Exathlon 长异常中段覆盖从 83.74% 提高到 99.81%，其余来源从 36.41% 降到 35.53%。需要独立验证持续状态和短故障两类能力。

## 先看哪些文件

1. 下载仓库后直接用浏览器打开 [细头实验与诊断](reports/diagnosis.html)。内嵌逐文件搜索、融合筛选和误报预算切换。另有[此前所有冻结实验](reports/legacy/多分辨率TRACE冻结推理实验.html)和[权重及多协议结果](reports/legacy/TRACE与多分辨率TRACE评测.html)。GitHub 网页里的 HTML 只显示源码。
2. [架构诊断和下一轮实验](docs/architecture.md)按证据说明低响应如何形成和维持。[粗检测头梯度](diagnostics/gradient/README.md)、[ATF 受控交换](diagnostics/atf/ATF_DIAGNOSIS.zh-CN.md)、[解码器末层分解](diagnostics/atf/DECODER_DIAGNOSIS.zh-CN.md)包含脚本、数学推导和逐窗数据。
3. [细头推理与复现命令](experiments/fine_only/README.md)介绍无标签接口与网格。[全部实验入口](experiments/README.md)提供运行顺序、模型提交和外部依赖。[脚本迁移清单](experiments/catalog.tsv)列出原脚本与重组后的相对路径和摘要。
4. 用 [结果目录](results/README.md)定位数据。[细头网格](results/tables/fine_grid.csv) · [早期网格](results/tables/legacy_grid.csv) · [缩放对照](results/tables/scale_controls.csv) · [按来源](results/tables/sources.csv) · [按文件](results/tables/series.csv) · [持续异常](results/tables/duration_sources.csv)。

## 本地复核

只复核公开数值需要 Python 3.10+ 和 NumPy。根目录运行以下命令。第一条审计只读，其后脚本按相同定义重建汇总与报告，不依赖 GPU 或原始数据。

```bash
python -m pip install -r experiments/requirements-audit.txt
python -B experiments/run.py audit
python -B experiments/run.py fine_tables
python -B experiments/run.py fine_duration
python -B experiments/run.py diagnosis_report
```

公开内容包含 6,312 个历史网格位置和 3,632 个直接细头位置。两者均含重复控制和排序等价项，不应相加宣称为独立算法数。另有 28 个缩放对照位置。原始观测、授权数据、训练权重、逐点中间缓存、个人环境配置与连接凭据不随仓库分发。重新跑前向请参照[固定模型版本和数据环境](experiments/README.md)。
