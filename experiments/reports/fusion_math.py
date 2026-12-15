"""Offline appendix for the two levels of MR-TRACE score aggregation."""
from html import escape

from fusion_ops import INNER, OUTER


_SHARED = {
    "mean": "算术平均 Σsᵢ/m。内层直接取模型缓存的等效 logit，再对重叠窗取均值。",
    "max": "取最大的 sᵢ。由于 Softplus 严格递增，内层可直接取最大的 zᵢ 再合窗。",
    "rms": "√(Σsᵢ²/m)。大分支的影响高于算术平均。",
    "top2": "取最大的两项相加除以 2。并列值按出现次数保留。",
    "median": "按数值排序。内层取 3 项中的第 2 项，外层取 6 项中的第 3、4 项的均值。",
    "lme": "ln(Σexp(sᵢ)/m)。以 logaddexp 计算对数和，再减 ln(m)。",
    "lehmer": "Σsᵢ² / max(Σsᵢ, ε)。每项权重与该项的非负证据成正比。",
    "geom": "exp(Σln(max(sᵢ, ε))/m)。低分支会压低结果。",
    "logit": "先求原始 logit 算术平均。内层直接合窗，外层对平均后的 logit 取一次 Softplus。",
}
_INTERNAL = {
    "fine": "只对细头的 z₁ 合窗。保留编码器和跨尺度特征交互。",
    "mid": "只对已插回窗内各时刻的 z₈ 合窗。",
    "slow": "只对已插回窗内各时刻的 z₃₂ 合窗。",
    "late": "每个内部分支先分别合窗，再合分支。结果为 ψ(Σᵢ φ(Mzᵢ)/3)。",
    "evidence": "先把每窗的等效 logit 还原为证据，再沿覆盖窗平均。结果为 ψ(Mφ(ℓ))。",
}
_EXTERNAL = {
    "trim": "六项去掉一个最高值与一个最低值，对剩下四项取均值。",
    "adj": "按 1、2、4、8、16、32 倍排列。五对相邻网格分别取几何均值 √(sᵢ sᵢ₊₁)，再等权平均。",
    "prob": "Σᵢ [1−exp(−sᵢ)]/6，等于逐网格取 Sigmoid 后的均值。",
    "rank": "对每个网格的整条时间序列取中秩百分位 Rᵢ(t)，然后在同一时刻跨网格平均。",
    "tail": "Σᵢ [−ln(1−Rᵢ(t))]/6。高百分位对应更大的尾部证据。",
    "support": (
        "设 uᵢ=Rᵢ−0.5。仅对 i≠j 计算 cᵢⱼ=max(0,〈uᵢ,uⱼ〉/max(‖uᵢ‖₂‖uⱼ‖₂, ε))。"
        "令 hᵢ=Σⱼ cᵢⱼ，按 Σᵢ hᵢ sᵢ(t)/Σᵢ hᵢ 融合原始证据。若权重总和为零，退回六项算术平均。"
    ),
    "balanced": "每个网格分别计算完整时间轴的均值 μᵢ，再取 Σᵢ [sᵢ(t)/max(μᵢ, ε)]/6。",
}


def _operators(title, names, formulas):
    terms = "".join(
        f"<dt>{escape(names[key])} <code>{key}</code></dt><dd>{escape(explanation)}</dd>"
        for key, explanation in formulas.items()
    )
    return f"<h3>{title}</h3><dl>{terms}</dl>"


def render():
    """Return a scoped HTML fragment, independent of evaluation progress or labels."""
    if set(INNER) != _SHARED.keys() | _INTERNAL.keys() or set(OUTER) != _SHARED.keys() | _EXTERNAL.keys():
        raise ValueError("Fusion operator definitions and documentation differ")
    glossary = (
        _operators("两层共用的九种规则", INNER, _SHARED)
        + _operators("内层另有五种规则", INNER, _INTERNAL)
        + _operators("外层另有七种规则", OUTER, _EXTERNAL)
    )
    return """<section id="fusion-math">
<style>
#fusion-math details{border-top:1px solid #dae4e4;padding:.68em 0}
#fusion-math summary{color:#164f50;font-weight:600}
#fusion-math details[open] summary{margin-bottom:.9em}
#fusion-math .fm-eq{font-size:17px;line-height:1.65;padding:.65em 1em;background:#f3f7f6;border-left:3px solid #37776e;overflow-wrap:anywhere}
#fusion-math dl{display:grid;grid-template-columns:minmax(155px,13em) minmax(0,1fr);line-height:1.55;margin:.45em 0 1.2em}
#fusion-math dt,#fusion-math dd{margin:0;border-bottom:1px solid #e2eaea;padding:.5em .5em .5em 0;overflow-wrap:anywhere}
#fusion-math dt{font-weight:600}
#fusion-math code{color:#456571;font-weight:400}
#fusion-math p,#fusion-math li{overflow-wrap:anywhere}
@media(max-width:640px){#fusion-math dl{display:block}#fusion-math dt{border:0;padding-bottom:0}#fusion-math dd{padding-top:.2em}}
</style>
<h2>双均值如何形成，粗尺度为何可能失去影响</h2>
<p><b>内层融合发生在一个窗口里，外层融合发生在整条序列上。</b>内层把 1×、8×、32× 三个解码头的输出对齐并合成一个值。外层把六种输入分辨率各自的结果还原到同一条时间轴后再合成。即使粗尺度的直接读出很弱，它的特征仍可能通过跨尺度融合进入细头。</p>
<details><summary>从观测到分数，逐步复现双均值</summary>
<p>设 φ(z)=ln(1+exp(z)) 为 Softplus，ψ(s)=s+ln(1−exp(−s)) 为其在 s&gt;0 上的反函数。这里把 φ(z) 称为证据，取值非负，允许超过 1。每个时刻的概率为 σ(z)=1−exp(−φ(z))。</p>
<ol>
<li><b>外部网格。</b>对整条长度 T 的观测分别按 d∈{1,2,4,8,16,32} 划分不重叠块。第 j 块的范围为 [jd,min((j+1)d,T))，取各列算术均值和实际首末行的时间中点。差分输入取相邻块均值的有符号后项减前项，位置用两块中心的中点。只有一个块时保留一个零向量。</li>
<li><b>逐网格切窗。</b>每个网格按窗口 2,048、步长 512 滑动，追加必要的右对齐末窗，短序列整段输入。每窗每列减中位数，若四分位距 IQR≥0.001，除以 max(0.001, IQR/1.349)，否则除以 1，截断到 [−30,30]。</li>
<li><b>窗内解码。</b>模型对当前窗执行三种内部分辨率的编码与特征交互。8×、32× 解码出的 logit 按实际时间中心线性插回该窗时间轴，端点外取最近值，只有有效邻居参与插值且权重重新归一化。记同一位置的三个 logit 为 z₁、z₈、z₃₂。设 V 为该位置有效分支集合，K=|V|。K=0 时屏蔽该点，K=1 时直接返回唯一有效 logit。</li>
</ol>
<p class="fm-eq">窗内证据 S = Σ<sub>i∈V</sub> φ(zᵢ) / K<br>窗内等效 logit ℓ = ψ(S)　　对应概率 p = σ(ℓ) = 1−exp(−S)</p>
<p>数值实现以 logsumexp 处理极小证据。z&lt;−30 时用 z 近似 ln φ(z)，ln S&lt;−25 时用 ln S 近似 ψ(S)。融合矩阵缓存要求三个头都有效，因此其中 K=3。</p>
<p>令 M 表示在每个网格位置上对覆盖该点的窗口取等权均值，I<sub>d</sub> 表示按网格中心线性插回原始时间轴，两端常值延拓。先平均重叠窗的等效 logit，再插值，随后取 Softplus。</p>
<p class="fm-eq">网格 logit Z<sub>d</sub>(t) = I<sub>d</sub>(Mℓ)(t)<br>外层双均值分数 B(t) = Σ<sub>d</sub> φ(Z<sub>d</sub>(t)) / 6</p>
<p>φ 与 ψ 都是非线性函数。只有在没有重叠平均和跨点插值，或相应输入恰好相同等特殊条件下，φ 与 ψ 才能直接抵消。把所有分支和窗口的证据一次平均，一般会得到不同的分数。</p>
</details>
<details><summary>查阅 14 个内层算子和 16 个外层算子的精确定义</summary>
<p>以下用 sᵢ=φ(zᵢ) 统一记号。内层 i 指同窗三路解码，m=3。外层 i 指对齐原轴后的六种输入网格，m=6，此处 zᵢ 即上式的 Z<sub>d</sub>(t)。除明确写出其他次序的算子，内层先将证据融合值送入 ψ，再由 M 合窗，外层直接输出融合分数。数值保护常数 ε=10⁻³⁰⁰，仅在涉及分母、取对数及通用内层反变换时使用。</p>
<p>中秩百分位 Rᵢ(t) 等于该网格整条序列中严格低于 sᵢ(t) 的点数，加上与其相同的点数的一半，再除以 T。涉及整段统计的规则适用于离线推理，不能直接当作在线检测的因果读出。</p>
""" + glossary + """
</details>
<details><summary>从点级 BCE 推导各分支的梯度</summary>
<p>训练时，异常检测只对窗内合成后的 ℓ 计算一次逐点二元交叉熵，外部六网格不参与训练。对标签已知且有有效观测的点，记 y∈{0,1}，省略全局有效点数的归一化。以下推导按实数运算，忽略极端负值处的数值近似。</p>
<p class="fm-eq">L = −y ln p − (1−y) ln(1−p)<br>∂L/∂S = (p−y)/p<br>∂L/∂zᵢ = (1−y/p) σ(zᵢ) / K，i∈V</p>
<p>因 dp/dS=1−p，且 dφ/dz=σ(z)，故同一点两个有效分支的非零梯度幅值之比为 σ(zᵢ)/σ(zⱼ)。算术均值给证据相同权重，传回各 logit 的梯度却可能相差几个数量级。仅给定 p 时，所有产生相同 S 的分解都有相同点级损失。</p>
<p>例如 y=1、三路 logit 为 (0,−17,−17) 时，梯度约为 (−0.64122,−5.31×10⁻⁸,−5.31×10⁻⁸)。若三路都为 −17，同一正例对每路的梯度又接近 −1/3。因此仅凭某个头的平均 logit，不能断定它在所有样本上都没有梯度。</p>
<h3>一个粗时刻同时覆盖正常点和异常点</h3>
<p>考虑插值前的粗 logit bⱼ，令 aₜⱼ 为它对原生时刻 t 的插值系数，z<sub>c</sub>(t) 为插值后的粗 logit。只考虑有效且有标签的点。定义 wₜ=aₜⱼ σ(z<sub>c</sub>(t))/Kₜ，未覆盖点的 wₜ=0。链式法则给出</p>
<p class="fm-eq">∂Σₜ Lₜ / ∂bⱼ = Σₜ wₜ(1−yₜ/pₜ)<br>r = Σ<sub>正例</sub> wₜ / Σₜ wₜ　　H = Σ<sub>正例</sub> wₜ / Σ<sub>正例</sub>(wₜ/pₜ)<br>∂Σₜ Lₜ / ∂bⱼ = (Σₜ wₜ)(1−r/H)</p>
<p>后两式要求正例权重和非零。r 是粗时刻支撑区间的加权异常比例，H 是其中正例预测概率的加权调和均值。若细头已能覆盖正例，且同一粗时刻还覆盖大量正常点，可能出现 r&lt;H，梯度下降会倾向压低该粗 logit。支撑区全为正常点时梯度为正。全为异常点且概率小于 1 时，梯度为负。</p>
<p>这给出了短异常和边界附近粗头受抑制的一种机制。共享参数、其他样本与梯度裁剪都会影响实际更新。上述局部导数不能直接推出某个训练步骤之后的权重变化，也不能单独解释长事件中段的表现。</p>
</details>
<details><summary>代码审计与本地 CPU 复核覆盖了哪些风险</summary>
<p>审计使用提交 <code>47e9113f2542b8f3daed7d3c48f0efb257df9d87</code>。在 <code>shifted_attention/</code> 下，<code>model.py</code> 第 339–343 行和 <code>multiresolution.py</code> 第 193–213 行从已初始化的细头深拷贝两个独立粗头。<code>model.py</code> 第 169–180 行将可训练参数分组，<code>train.py</code> 第 386–391、537–567 行执行 AdamW、梯度累积、裁剪和更新。第 70–89 行只对合成的异常 logit 计算点级 BCE。</p>
<p><code>multiresolution.py</code> 第 275–309 行执行多尺度编码、特征融合、解码和重建。根因定位读取细尺度的特征和点摘要，掩码重建只走细尺度路径。粗头的末端分类器没有单独的辅助目标。<code>evaluation/inference.py</code> 第 14–45、108–117 行移除重建与定位模块并严格加载检测参数，保留两套粗头。</p>
<p>本地 CPU 用 seed 17 随机初始化默认 47,044,495 参数模型。单窗为 257 点、3 列标准正态输入，所有点可见，合成标签由 t mod 19 &lt; 6 给出。仅用有效点 BCE 均值反传，三个末层线性权重的梯度范数依次为 0.67283、0.65270、0.73562。两个粗头各 31 个参数张量都有有限梯度，各有 29 个非零。优化器分组对每个参数恰好覆盖一次。</p>
<p>在同一输入上比较训练模式双任务、评估模式仅检测、内存中严格重载完整参数和移除定位后严格重载检测参数。三路对齐 logit 与合成 logit 的最大绝对差均为 0。另以四组三元 logit 分别验证正负标签，解析梯度对 FP32 自动微分的最大绝对差小于 6.61×10⁻⁸。</p>
<p>以上 CPU 检查只验证随机初始化时的计算路径与内存加载。它未测试实际 22k 参数文件的磁盘导出、GPU 混合精度、训练时多卡同步或完整优化轨迹。缓存融合值一致也不能单独保证三个头各自一致，幅度很小的分支可能被合成量掩盖。</p>
</details>
<details><summary>下一次训练前，如何区分粗头失效和粗特征失效</summary>
<ol>
<li>在固定的独立验证窗上，逐 checkpoint 记录各分支的 logit 分位数、证据占比 φ(zᵢ)/Σⱼφ(zⱼ)、正负点梯度范数和插值前梯度符号，按短事件、长事件边界与中段分组。核验三个头在原始权重和检测导出中的逐点对应关系。</li>
<li>先做冻结消融。保留跨尺度特征交互，仅取细头，再在相同细头下屏蔽粗到细的特征输入并重新归一化剩余门控。两者差值反映当前模型对粗特征通路的依赖。屏蔽会改变特征分布，若要归因于训练架构，还需同配方重训对照。</li>
<li>若确认粗解码缺少独立监督，可在保留原有主损失的基础上给 8×、32× 各加一项块级 BCE。第 j 个原生分块只统计有观测且标签已知的点，以其中异常比例为软目标，直接监督该块插值前的 logit。空块跳过，尾块用实际有效点数。每个尺度按有效点数加权后全局归一化，再在两尺度上平均，辅助权重由独立开发集选择。同步检查原生分辨率短事件和边界精度，防止粗粒度监督损害定位。</li>
</ol>
<p class="note">这些是后续验证建议。当前冻结推理不更改训练损失或模型参数。可查阅
<a href="branch_dump.py">分支缓存</a>、<a href="fusion_ops.py">融合算子</a>、
<a href="https://github.com/ayumurephael/Multi-resolution-TRACE/blob/47e9113f2542b8f3daed7d3c48f0efb257df9d87/shifted_attention/multiresolution.py">多尺度前向</a>、
<a href="https://github.com/ayumurephael/Multi-resolution-TRACE/blob/47e9113f2542b8f3daed7d3c48f0efb257df9d87/shifted_attention/train.py">训练损失</a>与
<a href="https://github.com/ayumurephael/Multi-resolution-TRACE/blob/47e9113f2542b8f3daed7d3c48f0efb257df9d87/shifted_attention/evaluation/inference.py">检测导出</a>。</p>
</details></section>"""
