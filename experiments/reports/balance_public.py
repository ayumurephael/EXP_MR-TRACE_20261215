"""Robust scale readout. Fixed matched contrasts, with the full file denominator."""
from base import *
from fusion_balance import EST,BLEND
D=HERE/'fusion51'
def render(s,table):
    if 'balance|ptrim|level8' not in s['results']:return ''
    keys=[('ptrim','level8'),('trim','contrast4')]
    def score(i,j):return s['results']['balance|'+i+'|'+j]
    data={sp:[read(f)for f in sorted((D/'balance-scores'/sp).glob('*.json'))] for sp in ('dev','eva')}
    assert [r['file']for r in data['eva']]==[r[0]for r in s['by_file']]
    def col(sp,i,j):return np.array([a['data']['balance'][i][j] for a in data[sp]])
    sources=np.array([r['source']for r in data['eva']])
    ref=np.array([r[3] for r in s['by_file']])
    both=~np.isin(sources,['MSL','SMAP'])
    text="""<section id="robust51"><h2>两种超过 50% 的固定规则</h2>
<p>这一组保留内部三个头的原始读出，改变原序列的外部融合和两路的相对权重。对每个时刻，记六个外倍率插值后的等效 logit 为 z₁ 到 z₆。原路分数记作 A。差分路 B 是另一组前向得到的六个 Softplus 分数的均值。令 x=R(A)、y=R(B)，R 为文件内全长中秩百分位。下列两个选择都是回顾性候选。</p>
<ol><li><b>概率域截尾 · 原路双份 · VUS-PR 50.1884%。</b> 每个时刻先把 z 转为 sigmoid(z)，等价于 1−exp(−Softplus(z))。丢掉最大最小各一项，其余四个取均值 A。再算 (2x⁸/3+y⁸/3) 的八次方根。截尾降低单个尺度孤立尖峰的影响。八次幂保留明显较强的那一路，原路的固定份额为 2/3。它只是等权和两种对称的双份权重之一，不能把这个比值视为已验证的普适常数。</li>
<li><b>证据域截尾 · 自适应比重 · VUS-PR 50.0429%。</b> 在六个 Softplus 分数上同样截尾求 A。对整段非负分数 v 计算 C(v)=1−mean(v)²/mean(v²)，它刻画分数分布的相对离散程度。设 w=C(A)/(C(A)+C(B))，输出 [w x⁴+(1−w)y⁴] 的四次方根。集中于少数时刻的证据获得更高权重，可能偏向短暂尖峰。权重只用当前文件中的未标注分数计算。</li></ol>
<p><b>两种方法都不能证明持续异常问题已解决。</b> 固定双份比重把原 MR 的 5% 预算中段覆盖率从 54.13% 提至 59.60%，和上一轮双路的 59.61% 几乎相同。预算收紧到 1% 后从上一轮的 43.47% 降到 37.25%。自适应方案在 1% 下保留了 43.45%，5% 下回落到 58.22%。</p>"""
    controls=[('mean','equal2'),('trim','equal2'),('trim','equal4'),('trim','level4'),('trim','level8'),('ptrim','equal8'),('ptrim','level4'),*keys,('trimrank','equal8')]
    rows=[]
    for i,j in controls:
        v=score(i,j);diag=v['diag']
        rows.append([EST[i],BLEND[j],f"{100*col('dev',i,j).mean():.4f}",f"{v['mean']*100:.4f}",f"{100*v['ex']:.2f}",f"{100*v['rest']:.2f}",f"{100*v['unique']:.2f}",f"{100*diag[0]:.2f}",f"{100*diag[3]:.2f}",f"{100*diag[4]:.2f}"])
    text+=table('逐项更换外层与末端读出，保留同一份原路和差分缓存。末行是本组开发首选。',['原路外层','末端融合','开发 12 ↑','测试 180 ↑','Exathlon ↑','其余 155 ↑','去重 164 ↑','中段 1% ↑','中段 5% ↑','短异常 5% ↑'],rows)
    text+='<h3>增益集中在两个来源</h3><p>以 49.1004% 双路均方根为参照，第一种规则在 MSL 和 SMAP 对全体均分分别贡献 +0.627、+0.463 个百分点。去掉这两个来源，其余 141 条平均变化为 −0.003 个百分点。第二种规则的相应变化为 −0.017 个百分点。两者在去重数据上仍有提升，绝对分数都低于 50%。</p>'
    lines=[]
    for i,j in keys:
        delta=col('eva',i,j)-ref
        ratios=np.array([delta[sources==a].mean()for a in np.unique(sources)])
        values=[delta[sources!=a].mean() for a in np.unique(sources)]
        lo,hi=np.quantile(np.random.default_rng(17).choice(ratios,(10000,17)).mean(1),[.025,.975])*100
        lines.append([EST[i]+' · '+BLEND[j],f"{100*delta.mean():+.3f}",f"{(ratios>0).sum()} / 17",f"{100*ratios.mean():+.3f}",f"{100*min(values):+.3f}",f"{100*delta[both].mean():+.3f}",f"[{lo:+.2f}, {hi:+.2f}]"])
    text+=table('相对上一轮的变化，单位为百分点。各来源先独立取文件均值，再等权重采样 10,000 次，种子为 17。区间未校正多重比较，只作敏感性检查。',['规则','全体 ↑','来源提升数 ↑','来源等权 ↑','留一最差 ↑','去掉 MSL、SMAP ↑','来源重采样 95%'],lines)
    exam=[]
    for k,(fn,g,x,b,v) in enumerate(s['by_file']):
        if fn[:3] in ('182','193','199','115','172'):
            exam.append([fn[:3]+' · '+g,*[f'{100*r:.3f}'for r in (x,b,*[col('eva',a,c)[k] for a,c in keys])]])
    text+=table('固定查看关注案例。第一种规则在 182、199 上弱于上轮双路；第二种规则保留了更多这两条序列的表现。'.replace('；','。'),['文件','原 MR ↑','上轮双路 ↑','概率截尾 L8 ↑','自适应 L4 ↑'],exam)
    text+='<details><summary>其余稳健外层和权重的完整定义</summary><p>以六条已对齐的 Softplus 分数为输入。用 u₁≤…≤u₆ 表示当前时刻排序值。除六尺度均值、平均概率、双侧截尾与中位数外，还考察以下 8 种外融合。</p><ul><li>双侧缩尾取 (2u₂+u₃+u₄+2u₅)/6。第二与第五项均值为 (u₂+u₅)/2。三均值取该量和中位数的平均，六项时与双侧截尾等价。</li><li>成对均值的中位数为所有 i≤j 共 21 个 (uᵢ+uⱼ)/2 的中位数。相邻均值的中位数按原始倍率顺序对 5 对相邻倍率求均值再取中位数。</li><li>对数域截尾先将四个中间值作 log1p，取均值再 expm1。概率域截尾使用 1−exp(−u)。秩域截尾对各倍率分别取整条时间秩，再在每一时刻去掉最高最低两项后平均。</li></ul><p>六种权重分别为 1/2、2/3、1/3，以及三种由曲线计算的权重。后者以 F(A)/(F(A)+F(B)) 得到原路份额。三个 F 依次为 E=mean(v)²/mean(v²)、1−E、std(R(v))。计算 E 前先除以该路最大值，全零时 E=0，二阶矩下限为 10⁻³⁰⁰。两路的 F 之和不超过 10⁻¹⁵ 时退回等权。最终计算 [w xᵖ+(1−w)yᵖ] 的 p 次方根，p∈{1,2,4,8}。12 × 6 × 4 共 288 个位置，包含并列对照。</p></details>'
    if (D/'balance-verified.json').exists():
        v=read(D/'balance-verified.json')
        assert v['ok'] and all(abs(score(*k.split('/'))['mean']-q['mean'])<1.e-10 for k,q in v['summary'].items())
        text+='<p>两个回顾候选均独立重算全部 180 份文件的时间秩与 VUS-PR，最大绝对偏差为 1.12 × 10⁻¹⁶ 以内。另对计算代价较低的 12 条直接调用官方原版函数，最大偏差小于 2.23 × 10⁻¹⁶。<a href="frozen_fusion.py">推理入口</a>　<a href="fusion_balance.py">融合算子</a>　<a href="balance_check.py">复算脚本</a>　<a href="fusion51/balance-verified.json">核验记录</a></p>'
    return text+'</section>'
