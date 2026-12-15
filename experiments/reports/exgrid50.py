from base import *
def render(table):
    measures=read(HERE/'analysis50/external50.json')
    total=read(HERE/'analysis50/ext-detail.json')
    assert set(total)==set(measures) and len(total)==25
    scales=['1','2','4','8','16','32']
    def col(row,key):
        return [row[g][key] for g in scales+['all']]
    def cell(x):
        c='#215b84' if x>=0 else '#a83b28'
        return f'<span style="color:{c};font-weight:600">{x:+.3f}</span>'
    first=[];second=[];third=[]
    for nr in ['全部','182','199']:
        names=[k for k in measures if nr=='全部' or k.startswith(nr)]
        for m,label in [('trace','TRACE'),('mr','MR')]:
            mat=[measures[k][m] for k in names]
            vs=np.array([col(t,'vus') for t in mat]).mean(0)
            first.append([nr,label]+[f'{v*100:.2f}' for v in vs])
            drop=[np.mean([t['drop'+s]-t['all']['vus'] for t in mat]) for s in scales]
            second.append([nr,label]+[cell(100*x) for x in drop])
            if nr!='全部':
                vals=total[names[0]][m]['mean']
                third.append([nr,label]+[cell(x) for x in vals+[sum(vals)]])
    four=[]
    for step in range(16000,25000,1000):
        a=read(HERE/f'tsb/mr/{step}/summary.json')
        x=[v for v in a['series'] if v['dataset']=='Exathlon']
        z=[v['metrics']['VUS-PR'] for v in a['series'] if v['dataset']!='Exathlon']
        lead=[next(v['metrics']['VUS-PR'] for v in x if v['file'].startswith(k)) for k in ['182','199']]
        four.append([str(step//1000)+'k']+[f'{100*d:.4f}' for d in [np.mean([v['metrics']['VUS-PR'] for v in x]),*lead,np.mean(z),a['metrics']['VUS-PR']]])
    header=['范围','模型']+[s+'×' for s in scales]
    return """<section id="scaleaudit"><h2>同为长异常，两组文件为什么失分</h2>
<p>分别只让每条外部网格输出分数，再从原始六尺度读出中逐一移除一个倍率。两个实验始终保留 MR 的内部通道与尺度计算。下表百分数来自相同的 25 条文件和相同权重。182 和 199 代表两组重复样本。</p>"""+table('表 E1　单一外倍率及六尺度原结果，VUS-PR ↑（%）',header+['六尺度'],first)+"""
<p><b>182 号在融合时被细尺度拖低。</b> MR 的 16× 单独达到 90.46%，六尺度为 70.92%。仅移除 2× 并对余下五种等权平均，就相对原始融合增加 8.96 个百分点。短视图的正常尖峰会拉高假警报的排序。</p>
<p><b>199 号同时存在长视图证据薄弱。</b> TRACE 的 32× 达到 96.97%，MR 只有 52.63%。MR 的 8× 仍有 83.21%。虽然 32× 单独得分低，移除它也会使融合再降 3.62 个百分点，说明它在一部分时刻仍有互补价值。固定删去某一尺度不能解决两种问题。</p>"""+table('表 E2　移除列中倍率后的 VUS-PR 变化 ↑（百分点）。正值表示其余五条平均更好。',header,second)+"""
<h3>把错误高分拆到各尺度</h3><p>每个模型分别取六尺度最终分数最高的前 1% 正常点，整组记为 H。令 M 为真实事件中间三分之一的所有点。每个倍率的贡献为 [mean_M(s_d) − mean_H(s_d)] / 6，各列之和严格等于两组原始融合分数均值差。负数说明这一倍率更偏向高分正常点。分数单位依模型而异，此处只解释模型自己的排序，不能把各列当作 VUS-PR 的变化。</p>"""+table('表 E3　真实中段相对高分正常点的分数差 ↑',header+['合计'],third)+"""
<p>182 号的 MR 在 8×、16×、32× 都对中段给出正贡献，仍抵不过 1×、2×、4× 的负贡献。199 号 MR 六列全负，说明最高分的正常点在全部尺度上都具备异常特征。只要这些正常点的集合不变，任何非负且总和为 1 的固定尺度权重都无法让这两组点的平均分差转正。这一结论只针对该均值差，换权后排序和 H 也可能改变。</p>
<details><summary>是否和训练步数有关</summary>"""+table('表 E4　相同外部协议下 MR 各训练步的 VUS-PR ↑（%）',['Step','Exathlon 25 条','182','199','其余 155 条','全部 180 条'],four)+"""
<p>MR 16k 在 Exathlon 上达到 93.90%，MR 22k 为 86.84%，但 22k 在其余 155 条上整体更好。这说明训练进度也有影响，无法单独归因于内部卷积。正式结果一直使用全局固定的 22k，未按来源切换。</p></details>
<p>即便把 Exathlon 25 条全部提高到 TimeRCD 的该来源均值，其余 155 条不变，整体也只能从 47.3942% 到约 49.03%。即使这 25 条全为 100%，整体约为 49.22%。Exathlon 值得优先改善，还需要其他来源贡献。</p>
<p class="note">此处为事后诊断，不用单倍率、删倍率或单来源选权结果替换正式分数。完整计算见 <a href="external50.py">逐倍率对照</a>、<a href="explain50.py">分数分解</a>、<a href="analysis50/external50.json">逐文件回执</a> 和 <a href="analysis50/ext-detail.json">逐事件贡献</a>。</p></section>"""
