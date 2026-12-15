"""Offline frozen-inference research sheet. Display no test-fitted recommendations."""
from base import *
from html import escape as e
import fc50,ex50,exgrid50
D=HERE/'analysis50'
def grab(k,default=None):
    p=D/(k+'.json')
    return read(p) if p.exists() else default
def table(title,headers,rows):
    return '<div class="box"><table class="paper"><caption>'+title+'</caption><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{c}</td>' for c in line)+'</tr>' for line in rows)+'</tbody></table></div>'
def interval(d):
    z=np.random.default_rng(17).choice(d,(10000,len(d)),replace=True).mean(1)
    a,b=np.quantile(z,[.025,.975])*100
    return f'[{a:+.2f}, {b:+.2f}]'
def cases(d):
    return f'{(d>1e-10).sum()} / {(abs(d)<=1e-10).sum()} / {(d< -1e-10).sum()}'
def ablation():
    full=grab('ablate')
    data=[full['rows'][f] for f in sorted(full['rows'])];assert len(data)==180
    groups=np.array([r['source'] for r in data])
    def v(k,j):return np.array([r['values'][k][j] for r in data])
    anchors=[('trace16000','TRACE · 16k'),('mr22000','Multi-resolution TRACE · 22k')]
    rows=[];bars=[];series=[]
    for i,(k,m) in enumerate(anchors):
        a,c=v(k,'raw'),v(k,'six')
        d=c-a
        assert np.allclose(a,v(k,'sigmoid'),rtol=0,atol=1e-10)
        rows.append([m,*[f'{100*v(k,j).mean():.4f}' for j in ('raw','three','six','logit')],f'{100*d.mean():+.4f}',cases(d),interval(d)])
        for j,(key,tint,label) in enumerate([('raw','#8da8b9','原分辨率'),('six','#146959','外部六尺度')]):
            x=100*v(k,key).mean()
            bars.append(f'<div class="abars"><span>{m if not j else ""}</span><small>{label}</small><div><i style="width:{x*2}%;background:{tint}"></i></div><b>{x:.4f}%</b></div>')
    g=[]
    for s in sorted(set(groups)):
        mask=groups==s
        r=[e(s),str(mask.sum())]
        for k,m in anchors:
            a,c=v(k,'raw')[mask],v(k,'six')[mask]
            r.extend([f'{a.mean()*100:.2f}',f'{c.mean()*100:.2f}',f'{(c-a).sum()*100/180:+.3f}'])
        g.append(r)
    g.sort(key=lambda r:float(r[-1]),reverse=True)
    for m,label in [('trace','TRACE'),('mr','MR')]:
        aa=[]
        for s in range(16,25):
            k=m+str(1000*s)
            if k not in data[0]['values']:continue
            a,c=v(k,'raw'),v(k,'six')
            ok=read(HERE/'tsb'/m/str(s*1000)/'summary.json')
            assert abs(c.mean()-ok['metrics']['VUS-PR'])<1e-10
            aa.append((s,a.mean()*100,c.mean()*100,cases(c-a)))
        for s,a,b,w in aa:
            series.append([label,str(s)+'k',*[f'<b class="win">{x:.4f}</b>' if x==max(r[j] for r in aa) else f'{x:.4f}' for j,x in enumerate([a,b],1)],f'{b-a:+.4f}',w])
    parity=grab('parity50',[])
    sanity=''
    if parity:
        assert len(parity)==12
        sanity=f'<p>直接调用 native 单尺度入口独立前向，每个模型各抽查 6 条，合计 12 次。逐点最大误差 {max(v["max_err"] for v in parity):.3g}。另对 3 条统计增强结果调用原始官方实现，VUS-PR 最大误差 {max(abs(v.get("official_diff",0)) for v in parity):.3g}。</p>'
    return '''<section id="external"><h2>外部多尺度贡献了多少</h2>
<p>固定同一模型的同一份权重，保留网络内部全部分支。两条路径都按 2,048 点切窗，步长为 512。差别发生在切窗前，单尺度只读取原始序列，六尺度还在完整序列上取 2、4、8、16、32 倍的块均值。最大视图的一个完整窗口跨越 65,536 个原始点，代价是丢失块内细节。</p>'''+''.join(bars)+table('表 1　同权重配对消融。各列为 VUS-PR ↑（%），变化与区间为百分点。',['模型','仅 1×','1 / 8 / 32','六尺度','六尺度均值 logit','六尺度 − 1×','升 / 平 / 降','95% 配对区间'],rows)+'''
<p>MR 的 1× 列依旧在模型内部运行 1、8、32 倍分支。固定六尺度优胜权重，MR 的原分辨率分数比 TRACE 高 1.34 个百分点，六尺度下差距缩小到 0.51 个百分点。两者的训练轨迹和权重也不同，无法把这个差值完全归因于内部下采样。外部分辨率的收益则由同权重配对直接测得。</p>
<p>Exathlon 的 25 条序列就为 TRACE 和 MR 的全局提升贡献了 7.250 和 6.476 个百分点。MR 在该来源从 40.2% 升至 86.8%，与在长上下文中看见异常前后状态的解释相符。MR 的逐文件增益中位数仅 +3.27 个百分点，TAO 的均值反而下降。粗化降低高频噪声并拉长可见范围，也可能稀释短脉冲。当前对照同时改变平滑、上下文与融合，不能区分三者单独的贡献。</p>
<details><summary>查看全部 18 份权重与 17 个来源</summary><p>若单独按原分辨率比较，TRACE 的最高值来自 18k，MR 来自 16k。主表继续固定六尺度优胜者，避免混入换权重的影响。</p>'''+table('表 2　按各自架构与推理方式分别标红最高值',['模型','Step','仅 1× ↑','六尺度 ↑','变化 ↑','升 / 平 / 降'],series)+table('表 3　来源对全局变化的贡献等于该来源所有配对差之和除以 180。',['来源','文件','TRACE 1× ↑','TRACE 六尺度 ↑','贡献 ↑','MR 1× ↑','MR 六尺度 ↑','贡献 ↑'],g)+'''</details>
<details><summary>打开公式、校验与统计口径</summary>
<p>每条序列移除含缺失特征的行，按原始顺序从首行划分不重叠块，尾块只计实际行。每个倍率独立滑窗，必要时增加右对齐末窗，短序列整段输入。每窗逐列减中位数，IQR≥0.001 时除以 max(0.001,IQR/1.349)，否则除以 1，截断至 ±30。先按覆盖次数平均重叠 logit，再按块内实际时间中点线性插值，两端常值延拓，得到 z_d(t)。</p>
<p>基线 B(t)=Σ<sub>d</sub> ln(1+exp(z_d(t)))/6。外部三尺度只保留 d∈{1,8,32}，分母改为 3。单尺度直接对 z₁ 取 Softplus。另做对照，先平均六条 logit 再评分。单条 logit 的 Sigmoid 和 Softplus 都严格保序，本次同权重两种单尺度分数的 180 条 VUS-PR 实测一致。多尺度先后顺序会改变排序。</p>
<p>每个倍率独立前向，所以直接取缓存 z₁ 可复现单尺度，不需重新抽窗。逐项核对数据指纹、checkpoint、周期、输出 SHA-256。固定的两份权重还逐文件复算六尺度，和基线误差低于 10⁻⁹。按官方 250 阈值和文件周期计算 VUS-PR，180 条等权。配对区间按同一文件的差值，以 seed 17 有放回重抽 10,000 次取均值的 2.5% 与 97.5% 分位，只描述文件抽样波动，未校正同来源相关性与选模。单尺度及三尺度均属于必要对照。</p>'''+sanity+'''</details></section>'''
def trace_gain(a):
    tier={v['file']:v['tier'] for v in read(HERE/'fc50.json')['records']}
    d=sorted((v-b,f,v,b) for f,v,b in a['pairs'])
    assert len(d)==180 and set(tier)==set(f for _,f,_,_ in d)
    groups=[];contrib=[]
    for i,txt in enumerate(['先排查误报','部分漏检','全部漏检','原本 ≥ 50%'],1):
        vals=np.array([u for u,f,v,b in d if tier[f]==i])
        contrib.append(vals.sum()/1.8)
        groups.append([txt,str(len(vals)),cases(vals),f'{vals.mean()*100:+.4f}',f'{vals.sum()/1.8:+.4f}'])
    ex=[z for z in d if '_Exathlon_' in z[1]]
    featured=[next(z for z in ex if z[1].startswith(f)) for f in ('182','199')]
    extext=f'<p>Exathlon 25 条等权均值从 {np.mean([z[3] for z in ex])*100:.2f}% 变为 {np.mean([z[2] for z in ex])*100:.2f}%。182 号的变化为 {featured[0][0]*100:+.2f} 个百分点，199 号的变化为 {featured[1][0]*100:+.2f} 个百分点。全部 25 个文件保留，未按来源切换推理。</p>'
    q=extext+table('按基线分组检查改进落点',['诊断组','条数','升 / 平 / 降','组内 Δ ↑','全局贡献 ↑'],groups)
    detail=table('逐序列配对结果，单位为百分数，差值为百分点',['文件','诊断组','六尺度 ↑','新规则 ↑','Δ ↑'],[[e(f),tier[f],f'{100*b:.4f}',f'{100*v:.4f}',f'{100*delta:+.4f}'] for delta,f,v,b in d[::-1]])
    return f'<p>95 条基线低分序列为全局贡献 {sum(contrib[:3]):+.4f} 个百分点，原本达标的 85 条贡献 {contrib[3]:+.4f} 个百分点。最大改善在 {e(d[-1][1].split("_id_")[0])}，变化 {d[-1][0]*100:+.2f} 个百分点。最大退化在 {e(d[0][1].split("_id_")[0])}，变化 {d[0][0]*100:+.2f} 个百分点。</p>'+q+'<details><summary>按配对增益降序查看全部 180 条</summary>'+detail+'</details>'
def study():
    rec=grab('release',{})
    phase=grab('progress',{})
    stats=grab('devbrief',[])
    locks=[grab('independent',{}),grab('lock',{})]
    names={'classic1':'尺度证据与原始统计','classic2':'分数互补','classic3':'分数再融合','advanced':'时间持续性与通道关系','texture':'局部模式与尾部','feedback':'跨组互补','input':'改变输入','joint':'输入与统计联合','refine':'联合方式复核'}
    msg=[];rows=[];detail=[]
    extra=grab('extra-public',{})
    if extra:rec['extra']=extra
    forward=grab('forward-public',{})
    if forward:rec['forward']=forward
    lasting=grab('lasting-public',{})
    if lasting and lasting['methods']:rec['lasting']=lasting
    safe=grab('safe-public',{})
    if safe:rec['safe']=safe
    for half in ['first','second','extra','forward','lasting','safe']:
        if half not in rec:continue
        q=rec[half]
        msg.append(f'<p class="note">本组在 {q["locked"]} 锁定，复核 {q["count"]} 条规则，保留 {len(q["methods"])} 条相对基线正增益。锁定文件 SHA-256 为 <code>{q["sha"]}</code>。</p>')
        for x in q['methods']:
            a=x['eva'];g=x['dev'];k=e(a['key'])
            assert a['gain']>0 and a['n']==180 and abs(a['base']-.473942169416)<1e-8
            diff=np.array([v-b for _,v,b in a['pairs']])
            title=('视图校准组首选' if k==safe.get('champion') else '逐轮递增组首选' if half=='forward' else '扩展组首选' if k==extra.get('champion') else '主组开发集首选' if k==rec.get('champion') else '预锁定对照')
            rows.append([f'<a href="#r{len(rows)}">{k}</a>',title,f'{g["gain"]*100:+.4f}',f'{a["score"]*100:.4f}',f'{a["gain"]*100:+.4f}',interval(diff),cases(diff)])
            by=table('来源内的变化',['来源','Δ VUS-PR ↑（百分点）'],[[e(s),f'{v*100:+.4f}'] for s,v in sorted(a['by_source'].items(),key=lambda p:-p[1])])
            detail.append(f'<article id="r{len(rows)-1}"><h3>{k} · {a["score"]*100:.4f}%</h3><p>开发集文件均值为 {g["score"]*100:.4f}%，来源等权增益 {g["source_gain"]*100:+.4f} 个百分点。固定该规则后，每次去掉一个来源，最低剩余开发集增益 {g["worst_leave_source"]*100:+.4f} 个百分点。正式集同一稳定性指标为 {a["worst_leave_source"]*100:+.4f}。</p>{trace_gain(a)}<p class="formula">{e(x["formula"])}</p><details><summary>比较 17 个来源</summary>{by}</details></article>')
    show=table('表 4　冻结 22k 的全量正增益。增益和区间为百分点。',['统一方法','身份','开发 Δ ↑','正式 VUS-PR ↑ (%)','正式 Δ ↑','Exathlon Δ ↑','95% 配对区间','升 / 平 / 降'],rows) if rows else '<p>尚无完成全量复核并确认正增益的方法。</p>'
    status='已完成主组。主组开发集首选'+('超过 50%。' if rec.get('confirmed') else '未在正式集证实超过 50%。') if rec.get('final') else '正在进行开发集探索与预锁定方案的全量复核。'
    if not rec.get('final'):
        for title,info in [('开发输入',phase),('第一组正式序列',grab('progress-independent',{})),('第二组正式序列',grab('progress-lock',{}))]:
            if info:status+=f'　{title} {info["ready"]}/{info["need"]}'
    out='<section id="trials"><h2>冻结 MR 22k 后能否超过 50%</h2><p class="hint">'+status+'</p>'+show
    out+='''<p>每个候选对整套数据采用一条规则。先在去重后的 12 条 Tuning 序列上做开发，每条来自 7 个来源之一。排名以文件等权增益和来源等权增益的较小值优先，再比较删去任一来源后的最差剩余增益、文件均值与方法名。两种增益都为正才进入复核。固定规则的删一来源检查不等于重新训练的交叉验证。</p>
<p>先对尺度统计、概率和秩、通道以及局部状态分组。前一轮的靠前规则进入下一轮的互补组合。另一路在全部观测上改变输入视图，并把这一组与开发集选定的读出结合。两组分别在复核前保存规则图与代码摘要。后组只读取开发回执，正式检测程序与候选生成程序分开。每轮保留一个符合条件的候选，在正式集复核后仅列实测正增益。不按文件切换权重或算法，不假设开头正常。</p>
<p>22k 来自对九个 checkpoint 的历史回顾。正式集用于诊断和配对验证。多方案中只展示正增益有选择偏差，应重点看预先确定的开发集首选，并用新数据进行独立外部验证。任何真实提升不足 2.6058 个百分点的规则都没有达到本次目标。</p>'''
    if extra:out+=f'<p>另用 {sum(extra["counts"])} 个候选项检查上下文状态与相似片段。按开发集文件增益、来源增益和最差删一来源增益的最小值排序。每轮只复核三者都为正的组内首选，组合在开发集不再进步时停止，最多三轮。</p>'
    if safe:out+='<p>最后一组使用开发集选出的增量视图，比较 21 个分位数校准和条件融合方案。各家族正增益候选按开发集短组、长组、文件、来源和删一来源五项增益的最小值排序后各自锁定一项。</p>'
    elif grab('safe-lock'):out+='<p>补充的 21 个增量视图校准与融合规则已在开发集比较，正式复核结果待回传。</p>'
    if lasting:out+=f'<p>持续异常对照对 {lasting["total"]} 项时长相关候选做了独立开发检查。按开发序列事件时长中位数排序，各取六条为短事件组与长事件组。只有文件、来源、长事件组三项平均增益皆为正，才可进入下一步正式复核。</p>'
    if forward:out+=f'<p>最后以开发集稳健增益做前向选择，依次比较的候选项数为 {"、".join(str(n) for n in forward["counts"])}。从五组输入各取稳健增益最高的一项，每步融合一个尚未使用的分支，只有最差增益严格上升才继续。达到开发目标、没有提升或五组用尽即停止。整条组合在正式复核前一次性锁定。</p>'
    if stats:out+='<p>开发集已比较 '+str(sum(r['count'] for r in stats))+' 个候选项，含不同轮次的重复对照。</p><p>'+'　·　'.join(names[q['tag']]+' '+str(q['count']) for q in stats)+'</p>'
    if rows:
        known=[x['eva']['score'] for k in ('first','second','extra','forward','lasting','safe') for x in rec.get(k,{}).get('methods',[])]
        best=max(known)
        txt=(f'距 50% 仍差 {(0.5-best)*100:.4f} 个百分点。' if best<=.5 else '有统一规则在本次回顾性复核超过 50%。')
        out=out.replace('<p class="hint">',f'<p class="hint">上一轮已复核方案的最高描述性分数为 <b>{100*best:.4f}%</b>。{txt} ')
    return out+''.join(msg)+''.join(detail)+'</section>'
def _history():
    return '''<style>.abars{display:grid;grid-template-columns:240px 90px minmax(0,1fr) 90px;align-items:center;font-variant-numeric:tabular-nums;padding:.35em 0}.abars div{background:#eef3f5}.abars i{display:block;height:1.1em}.abars b{text-align:right}.abars span{font-weight:600}code,.formula,article h3{overflow-wrap:anywhere}.formula{white-space:pre-line;max-width:100ch}.abars:has(span:not(:empty)){margin-top:1em}article{scroll-margin:1em}.jump a{margin-right:1.5em}@media(max-width:750px){.abars{grid-template-columns:75px 1fr 78px}.abars span{grid-column:1/-1}.abars span:empty{display:none}}</style>
<p class="jump"><a href="#external">推理端对照</a><a href="#fc50">失败案例</a><a href="#ex50">Exathlon 专项</a><a href="#scaleaudit">六个倍率的贡献</a><a href="#trials">上一轮实验记录</a><a href="#files">代码与回执</a></p>
<p class="lede">两份最高分都使用了推理端六尺度。相同权重只输入原始分辨率，TRACE 从 46.8885% 降到 33.0391%，Multi-resolution TRACE 从 47.3942% 降到 34.3811%。下文简称后者为 MR。</p><div class="splits"><div class="mini"><small>Exathlon · TimeRCD</small><strong>98.65%</strong>25 条文件均值</div><div class="mini"><small>Exathlon · TRACE 16k</small><strong>94.50%</strong>外部六尺度</div><div class="mini"><small>Exathlon · MR 22k</small><strong>86.84%</strong>外部六尺度</div></div>
<p><a href="#ex50">重点查看 199 号和 182 号</a>。MR 在 5% 正常点误报预算下覆盖所有 106 个事件，但在 1% 预算下只覆盖 39.91% 的中段点。单看事件命中数会漏掉这个差距。下列单项观察均固定全套 180 条使用同一规则。</p>
<p>跨通道变化残差将 MR 的 Exathlon 均值提高到 89.35%，182 号和 199 号分别提高到 76.00% 和 78.09%。其余 155 条合计略有回落，因此同时报告各条规则在全部 180 条上的变化。两条曲线在不同模型中的数值范围不可直接比较。</p>'''+ablation()+fc50.render()+ex50.render().replace('你圈出的 8 条','截图中的 8 条')+exgrid50.render(table)+study()+'''<section id="files"><h2>复现入口</h2><p>脚本见 experiments 目录，命令行入口为 experiments/run.py。正式曲线和开发规则分目录保存。</p>'''+''.join('<p>'+k+'　'+'　'.join(f'<a href="{f}">{f}</a>' for f in v if script(HERE/f).exists())+'</p>' for k,v in [
    ('原始推理及对照',['detector.py','ablate50.py','metric_tiles.py','analysis50/ablate.json']),
    ('开发集与读出',['disjoint.json','study50.py','exploration_rules.py','advanced50.py','texture50.py']),
    ('递增选择与核验',['forward50.py','analysis50/forward-lock.json','analysis50/forward-public.json','verify50.py','analysis50/parity50.json']),
    ('增量视图校准',['safeview50.py','analysis50/safe-lock.json','analysis50/safe-public.json']),
    ('时长与多尺度复核',['lasting50.py','lasting_eval50.py','analysis50/lasting-lock.json']),
    ('局部与远距状态',['rescue50.py','state50.py','walk50.py','analysis50/extra-lock.json','analysis50/extra-public.json']),
    ('输入和融合',['gpu50.py','neural50.py','neural_views.py','iterate50.py']),
    ('预先锁定与结果',['analysis50/independent.json','analysis50/lock.json','analysis50/release.json']),
    ('复现与同步',['fc50.py','page50.py'])])+'</section>'


def render():
    if not (HERE/'fusion51/added.json').exists():return _history()
    import fusion_show,persistence
    return fusion_show.render(table)+persistence.render()+'<h2 id="history">前期推理对照与案例</h2>'+_history()
