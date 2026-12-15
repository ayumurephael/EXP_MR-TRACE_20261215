"""Post-hoc, file-paired diagnostics. Never import from a predictor or a tuning loop."""
from __future__ import annotations
from pathlib import Path
from html import escape
from collections import Counter,defaultdict
import hashlib, json, os, statistics, math, sys, uuid

ROOT=Path.cwd()
from base import DATA as BENCHMARKS
DATA=BENCHMARKS/'TSB-AD-M'
RANKS={'mr':22000,'trace':16000}
SUMS={k:ROOT/'tsb'/k/str(step)/'summary.json' for k,step in RANKS.items()}
CACHE=ROOT/'fc50.json'
FRAG=ROOT/'fc50.html'
def read(path): return json.loads(path.read_bytes())
def sha(blob): return hashlib.sha256(blob).hexdigest()
def save(path,s):
    tmp=path.with_suffix('.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(s,encoding='utf8')
    os.replace(tmp,path)
def curve(k,row):
    import numpy as np
    a=np.load(SUMS[k].parent/'viewer'/(Path(row['file']).stem+'.npy'),allow_pickle=False)
    assert sha(a.tobytes())==row['score_sha256'] and np.isfinite(a).all() and a.shape==(row['n'],)
    return a
def diagnostics(score,y,events,seed,raw=False):
    import numpy as np
    # Compare all four signals at exactly the same number of normal points flagged.
    norm=score[~y]
    k=len(norm)//20
    assert k>0
    cut=np.partition(norm,len(norm)-k)[len(norm)-k]
    pred=score>cut
    need=k-int(pred[~y].sum())
    eq=score==cut
    if int(eq.sum())==need:pred|=eq
    else:
        tie=np.random.Generator(np.random.PCG64(seed)).permutation(len(y))
        v=tie[eq & ~y]
        pred|=eq & (tie>=np.partition(v,len(v)-need)[len(v)-need])
    assert int(pred[~y].sum())==k
    npos=int(y.sum()); matched=int((pred & y).sum())
    d=dict(coverage=matched/npos,hit_points=matched,cut=float(cut),fp=k)
    if raw:return d
    a=np.cumsum(np.r_[0,pred.astype('int64')])
    left,right=np.asarray(events).T
    counts=a[right]-a[left]
    q=(right-left)//4
    inner=left+q; outer=right-q
    midn=np.where(q>0,outer-inner,0)
    midhits=np.where(q>0,a[outer]-a[inner],0)
    edgehits=np.where(q>0,counts-midhits,0)
    edgen=2*q
    def scope(hits,total):
        return dict(n=int(total.sum()),hits=int(hits.sum()),rate=float(hits.sum()/total.sum()) if total.sum() else None)
    peak=np.partition(score,len(score)-npos)[len(score)-npos]
    top=score>peak
    ties=score==peak
    # Expected count under uniform tie breaking around the Kth score.
    fp=float((top & ~y).sum()) + (npos-int(top.sum()))*((ties & ~y).sum()/ties.sum())
    touched=int((counts>0).sum())
    d.update(events_hit=touched,event_rate=touched/len(events),edge=scope(edgehits,edgen),middle=scope(midhits,midn),
             top_fp=float(fp),top_fp_rate=float(fp/npos),short=scope(np.where(q==0,counts,0),np.where(q==0,right-left,0)))
    assert d['edge']['n']+d['middle']['n']+d['short']['n']==npos
    assert d['edge']['hits']+d['middle']['hits']+d['short']['hits']==matched
    return d
def channel_max(x,deriv):
    import numpy as np
    # Copy at most eight columns per batch. Channel means and variances include all valid points.
    score=np.zeros(len(x),np.float64)
    for j in range(0,x.shape[1],8):
        z=x[:,j:j+8].copy()
        if deriv:
            z=np.diff(z,axis=0)
        z-=z.mean(0)
        scale=np.sqrt(np.mean(z*z,0))
        valid=scale>0
        z[:,~valid]=0
        z[:,valid]/=scale[valid]
        dest=score[1:] if deriv else score
        np.maximum(dest,np.max(np.abs(z),axis=1),out=dest)
    assert np.isfinite(score).all()
    return score
def classify(m):
    if m['vus']>=.50:return 4
    if min(m['coverage'],m['event_rate'])>=.5:return 1
    if m['events_hit']:return 2
    return 3
def build():
    import numpy as np, pandas as pd
    refs={r['file']:r for r in read(ROOT/'case_assets/reference.json')['cases'] if r['suite']=='tsb'}
    s={k:read(v) for k,v in SUMS.items()}
    rows={k:{r['file']:r for r in v['series']} for k,v in s.items()}
    assert len(refs)==180 and set(refs)==set(rows['mr'])==set(rows['trace'])
    result=[]
    for i,(name,r) in enumerate(sorted(refs.items())):
        f=DATA/name
        assert sha(f.read_bytes())==r['source_sha256']
        frame=pd.read_csv(f)
        frame=frame.loc[frame.drop(columns='Label').notna().all(axis=1)]
        y=frame.pop('Label').to_numpy('uint8')
        assert sha(y.tobytes())==r['label_sha256'] and len(y)==r['n']
        y=y.astype(bool)
        events=np.flatnonzero(np.diff(np.r_[0,y,0])).reshape(-1,2).tolist()
        assert events==r['events']
        lengths=[b-a for a,b in events]
        rec=dict(file=name,source=r['dataset'],n=len(y),channels=r['channels'],n_events=len(events),n_pos=int(y.sum()),
                 median_length=float(statistics.median(lengths)),max_length=max(lengths),prevalence=float(y.mean()),source_sha=r['source_sha256'])
        seed=int.from_bytes(hashlib.sha256(name.encode()).digest()[:8],'big')
        for key in RANKS:
            row=rows[key][name]
            assert row['step']==RANKS[key] and row['model']==key and row['checkpoint_sha256']==s[key]['checkpoint_sha256'] and row['source_sha']==r['source_sha256']
            rec[key]=dict(diagnostics(curve(key,row),y,events,seed),vus=row['metrics']['VUS-PR'],score_sha=row['score_sha256'])
        x=frame.to_numpy(dtype='float64')
        assert x.shape==(len(y),r['channels']) and np.isfinite(x).all()
        for key,deriv in [('level',False),('diff',True)]:
            rec[key]=diagnostics(channel_max(x,deriv),y,events,seed,True)
        del x,frame
        rec['tier']=classify(rec['mr'])
        rec['deficit_pp']=max(0,.5-rec['mr']['vus'])*100/len(refs)
        result.append(rec)
        if i%20==19:print(i+1,'/ 180',flush=True)
    for key in RANKS:
        assert abs(statistics.fmean(r[key]['vus'] for r in result)-s[key]['metrics']['VUS-PR'])<1e-12
    result.sort(key=lambda r:(r['tier'],-r['deficit_pp'],r['file']))
    d=dict(schema=1,steps=RANKS,checkpoint_sha={k:v['checkpoint_sha256'] for k,v in s.items()},
           summaries_sha={k:sha(v.read_bytes()) for k,v in SUMS.items()},n=len(result),records=result)
    save(CACHE,json.dumps(d,ensure_ascii=False,separators=(',',':'),allow_nan=False))
    return d

def fmt(v,dec=2):
    return '—' if v is None else f'{v*100:.{dec}f}'
def avg(g,k='vus',m='mr'):
    return statistics.fmean(r[m][k] for r in g)
def pooled(g,k):
    total=sum(r['mr'][k]['n'] for r in g)
    return None if not total else sum(r['mr'][k]['hits'] for r in g)/total
def diff(g):
    return (avg(g)-avg(g,m='trace'))*100
def delta(r):
    return r['mr']['vus']-r['trace']['vus']
TIERS={1:'先排误报',2:'补回漏段',3:'重查输入',4:'守住已有表现'}
def card(rec,ref,blurb):
    import numpy as np
    file=rec['file']; n=rec['n']
    events=ref[file]['events']
    lo,hi=max(events,key=lambda p:p[1]-p[0])
    pad=max(32,hi-lo)
    start=max(0,lo-pad);end=min(n,hi+pad)
    coords=lambda t:72+(t-start)*580/(end-start)
    # Two views share a time axis. Preserve all sample minima and maxima within 240 bins.
    grid=np.linspace(start,end,min(240,end-start)+1,dtype='int64')
    title=escape(file.split('_id_')[0])
    svg=[f'<svg viewBox="0 0 670 322" role="img" aria-label="{title} 最长事件附近两模型的原始异常分数"><title>{title} 事件 {lo} 至 {hi-1}</title>']
    for j,(key,caption,color) in enumerate([('mr','MR · 22k','#126858'),('trace','TRACE · 16k','#2b6191')]):
        row=rec[key];a=curve(key,dict(file=file,n=n,score_sha256=row['score_sha']))
        cut=row['cut'];limit=max(float(a[start:end].max()),cut,1e-12)*1.05
        floor=130+j*146
        y=lambda value:floor-96*value/limit
        svg.append(f'<text x="72" y="{floor-106}" fill="{color}" font-size="18" font-weight="650">{caption}</text><text x="652" y="{floor-106}" text-anchor="end" fill="#546575">阈值 {cut:.3g}</text>')
        for l,h in events:
            if l>=end or h<=start:continue
            x=coords(max(start,l));width=coords(min(h,end))-x
            svg.append(f'<rect x="{x:.2f}" y="{floor-96}" width="{max(.6,width):.2f}" height="96" fill="#f8dfd4"/>')
        for v in (0,limit/2,limit):
            svg.append(f'<path d="M72 {y(v):.2f}H652" stroke="#c9d5db"/><text x="63" y="{y(v)+5:.2f}" text-anchor="end" fill="#405160">{v:.3g}</text>')
        pts={start,end-1}
        for left,right in zip(grid[:-1],grid[1:]):
            q=a[left:right]
            pts.update((int(left+q.argmin()),int(left+q.argmax())))
        points=' '.join(f'{coords(i+.5):.2f},{y(a[i]):.2f}' for i in sorted(pts))
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.9" stroke-linejoin="round"/><path d="M72 {y(cut):.2f}H652" stroke="#a03f33" stroke-dasharray="5 4" stroke-width="1.6"/>')
    for v,t in [(start,'start'),((end+start)//2,'middle'),(end-1,'end')]:
        svg.append(f'<text x="{coords(v):.2f}" y="303" fill="#495866" text-anchor="{t}">{v:,}</text>')
    svg.append('</svg>')
    return (f'<article><h4>{rec["tier"]} · {title}　MR {fmt(rec["mr"]["vus"])}%</h4>'
            +''.join(svg)+f'<p>{blurb}</p></article>')
def table(cap,cols,content,attr=''):
    return ('<div class="box"><table class="paper" '+attr+'><caption>'+cap+'</caption><thead><tr>'
            +''.join('<th>'+v+'</th>' for v in cols)+'</tr></thead><tbody>'+''.join(content)+'</tbody></table></div>')
def tr(cols,attr=''):
    return '<tr '+attr+'>'+''.join('<td>'+v+'</td>' for v in cols)+'</tr>'
def pairfile(records):
    path=ROOT/'analysis50/ablate.json'
    if not path.is_file():return {}
    rows=read(path)['rows']
    if len(rows)!=180:return {}
    values={}
    for r in records:
        t=rows[r['file']]['values']['mr22000']
        if abs(t['six']-r['mr']['vus'])>1.e-8:raise ValueError('MR mismatch in paired readout')
        values[r['file']]=(t['six']-t['raw'])*100
    return values
CSS="""<style>
#fc50 .fc50-plot{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1.25em}
#fc50 .fc50-plot article{min-width:0;border-top:2px solid #42635e;padding-top:8px}
#fc50 .fc50-plot svg{display:block;width:100%;font-family:Cambria,'Microsoft YaHei',serif;font-size:17px}
#fc50 .fc50-plot h4{margin:.6em 0;font-weight:600}
#fc50 .fc50-plot p{font-size:.93rem;margin-top:.25em}
#fc50 .fc50-bar{display:inline-block;background:#dbece6;height:.8em;vertical-align:middle;margin-right:.5em}
#fc50 .fc50-bar i{display:block;background:#2c7465;height:.8em}
#fc50 .fc50-control{display:flex;flex-wrap:wrap;align-items:center;gap:1em;margin-top:.75em}
#fc50 .fc50-control input,#fc50 .fc50-control select{padding:.45em;border:1px solid #9caeb1;border-radius:3px;color:inherit;background:white;font:inherit;max-width:100%}
#fc50 summary{cursor:pointer;color:#15516b;font-weight:600}
#fc50 .fc50-all .box{max-height:70vh;overflow:auto}
#fc50 .fc50-all th{position:sticky;top:0;z-index:2;background:#eef5f3}
#fc50 .fc50-all th:first-child,#fc50 .fc50-all td:first-child{position:sticky;left:0;z-index:1;background:#eef5f3}
#fc50 .fc50-all th:first-child{z-index:3}
#fc50 .fc50-all .box td:first-child{font-size:.87rem}
#fc50 code{overflow-wrap:anywhere}
@media(max-width:1050px){#fc50 .fc50-plot{grid-template-columns:1fr}#fc50 .fc50-plot svg{max-width:710px}}
@font-face{font-family:"WB-Latin-TNR";src:local("Times New Roman"),local("TimesNewRomanPSMT"),local("Times");unicode-range:U+0000-00FF,U+0100-024F,U+1E00-1EFF,U+2000-206F,U+20A0-20CF,U+2100-214F,U+2150-218F,U+2190-22FF,U+25A0-25FF,U+FB00-FB4F;}
@font-face{font-family:"WB-Hans-Noto";src:local("Noto Sans SC"),local("Noto Sans SC VF"),local("Noto Sans CJK SC"),local("Source Han Sans SC"),local("Microsoft YaHei");unicode-range:U+2E80-2EFF,U+3000-303F,U+3100-312F,U+31A0-31BF,U+3400-4DBF,U+4E00-9FFF,U+F900-FAFF,U+FE10-FE1F,U+FE30-FE4F,U+FF00-FFEF,U+20000-2FA1F;}
html,body,html body *:not(.katex):not(.katex *){font-family:"WB-Latin-TNR","WB-Hans-Noto","Times New Roman","Noto Sans SC","Microsoft YaHei",sans-serif !important;}
</style>"""
JS="""<script>(()=>{const root=document.getElementById('fc50'),box=root.querySelector('.fc50-all'),rows=Array.from(box.querySelectorAll('tbody tr')),tier=box.querySelector('select'),search=box.querySelector('input'),out=box.querySelector('output');function apply(){const q=search.value.toLowerCase().trim();let n=0;for(const r of rows){r.hidden=!!((tier.value&&r.dataset.tier!==tier.value)||(q&&!r.dataset.name.includes(q)));if(!r.hidden)n++}out.textContent='显示 '+n+' / 180 条'}tier.addEventListener('change',apply);search.addEventListener('input',apply);apply()})();</script>"""

def render():
    """Build an isolated section from cached measurements, without running any model."""
    if not CACHE.is_file():return ''
    a=read(CACHE)
    assert a['schema']==1 and a['steps']==RANKS and all(a['summaries_sha'][k]==sha(p.read_bytes()) for k,p in SUMS.items())
    records=a['records'];n=len(records); assert n==180
    ab=pairfile(records)
    idx=ROOT/'case_assets/reference.json'
    ref={r['file']:r for r in read(idx)['cases'] if r['suite']=='tsb'} if idx.is_file() else {}
    byid={int(r['file'].split('_')[0]):r for r in records}
    assert len(byid)==180
    tiers={i:[r for r in records if r['tier']==i] for i in TIERS}
    groups=defaultdict(list)
    for t in records:groups[t['source']].append(t)
    def gap(g):return sum(t['deficit_pp'] for t in g)
    base=avg(records)*100; needed=50-base; after=base+gap(tiers[1])
    prefix=f"""<section id="fc50">{CSS}
<h2>哪些异常值得先查</h2>
<p>固定两套六尺度分数，MR 22k 在 180 条中有 <b>{sum(delta(r)>0 for r in records)} 条</b>超过 TRACE 16k，整体领先 {diff(records):.4f} 个百分点。
要严格超过 50%，还需净增 <b>超过 {needed:.4f} 个百分点</b>。假设其余文件完全不变，先把第一组 {len(tiers[1])} 条全部补到 50%，均值也仅到 {after:.4f}%。因此值得同步研究第二组的持续漏报。</p>
<p>只在这里用真实标签固定每个文件的正常点误报预算为 5%。先检查分数能否命中事件、覆盖异常点，再检查最高分是否被正常波动占据。下表按已观察到的证据从多到少排查，顺序代表工作假设，实际改进难度仍需验证。分组、诊断阈值和文件编号均不输入模型或候选选择程序。</p>"""
    t=[]
    for i,g in tiers.items():
        t.append(tr([str(i)+' · '+TIERS[i],str(len(g)),fmt(avg(g)),f'{diff(g):+.2f}',fmt(avg(g,'event_rate')),fmt(avg(g,'coverage')),fmt(avg(g,'top_fp_rate')),f"{gap(g):.4f}"]))
    shared=table('排查顺序　各文件等权。比例用百分数，差值和缺口用百分点。',['队列','条数','MR VUS-PR ↑','MR − TRACE ↑','命中事件 ↑','覆盖异常点 ↑','前 K 名正常占比 ↓','补到 50% 的总贡献'],t)
    issue=f"""<p class="note">低于 50% 的文件中，第 1 组的异常点覆盖率和事件命中率都至少为 50%，第 2 组命中过事件但未同时满足两项条件，第 3 组完全没有命中。其余列入第 4 组以检查退化。K 为该文件真实异常点数。总贡献按每条 max(0, 0.50 − VUS-PR) × 100 / 180 求和。它是其他文件都不变时的算术情景，不是预计增益。</p>
<h3>三种不同的失败表现</h3>
<p class="note">各图取所示文件最长真实事件及其前后各一段等长上下文。浅橙标出真实事件，虚线为同一误报预算对应的分数线。横轴从零开始，纵轴为各自实际六尺度分数，两个模型使用独立纵轴。正文使用全文件统计。</p>"""
    examples=[(20,'两个事件均命中，1,047 个异常点也覆盖了 763 个。不过前 1,047 名中有 1,034 个正常点，稀少的真实异常被挤出排名前列。应先检查各尺度的错误峰值是否反复出现。只改报警阈值不会改变 VUS-PR。'),
              (51,'一个持续 1,191 点的事件，首尾命中 177 / 594 点，中段仅 3 / 597。现有分数对起止变化更敏感。可验证跨段的水平差与分布差能否保留持续证据，同时检查短事件的定位损失。'),
              (18,'六次事件共 2,306 个异常点，两模型都没有命中。直接查看标准化的原始幅值和一阶变化，按同样误报预算却分别覆盖 21.34% 和 39.33%。值得检查快速变化进入粗尺度前是否已被均值抵消。')]
    try:
        if not ref:
            raise FileNotFoundError('Optional case manifest absent')
        plots='<div class="fc50-plot">'+''.join(card(byid[key],ref,txt) for key,txt in examples)+'</div>'
    except FileNotFoundError:
        issue=issue[:issue.index('各图取所示文件')]+'本页以指标条形图呈现 5% 误报预算下的全文件结果。逐点时序未随归档公开。</p>'
        def compact(rec,blurb):
            title=escape(rec['file'].split('_id_')[0])
            lines=[]
            for model,label,color in (('mr','MR 22k','#126858'),('trace','TRACE 16k','#2b6191')):
                for metric,caption in (('vus','VUS-PR'),('coverage','异常点覆盖'),('event_rate','事件命中')):
                    u=rec[model][metric]
                    y=32+34*len(lines)
                    lines.append(f'<text x="5" y="{y}" font-size="16" fill="{color}">{label} · {caption}</text><rect x="195" y="{y-14}" width="365" height="16" fill="#edf2f3"/><rect x="195" y="{y-14}" width="{365*u:.4f}" height="16" fill="{color}"/><text x="650" y="{y}" text-anchor="end" font-size="16">{fmt(u)}%</text>')
            return f'<article><h4>{title}</h4><svg viewBox="0 0 670 220" role="img" aria-label="{title} 检测指标">{"".join(lines)}</svg><p>{blurb}</p></article>'
        plots='<div class="fc50-plot">'+''.join(compact(byid[key],txt) for key,txt in examples)+'</div>'
    names=sorted(groups,key=lambda k:(-gap(groups[k]),k));maxgap=max(gap(g) for g in groups.values())
    lines=[]
    for k in names:
        g=groups[k]
        bar=f'<span class="fc50-bar" style="width:86px"><i style="width:{gap(g)/maxgap*100:.3f}%"></i></span>{gap(g):.3f}'
        lines.append(tr([escape(k),str(len(g)),' / '.join(str(sum(t['tier']==i for t in g)) for i in (1,2,3)),bar,fmt(avg(g)),f'{diff(g):+.2f}',fmt(avg(g,'coverage')),fmt(pooled(g,'edge')),fmt(pooled(g,'middle')),fmt(avg(g,'coverage','level')),fmt(avg(g,'coverage','diff'))]))
    source=table('17 个来源　按把低分文件补到 50% 时对总均值的贡献降序。首尾和中段按点汇总，其他比例按文件平均。',['来源','条数','组 1 / 2 / 3','总贡献（百分点）','MR VUS-PR ↑','对 TRACE 差 ↑','MR 覆盖 ↑','首尾 ↑','中段 ↑','幅值覆盖 ↑','差分覆盖 ↑'],lines)
    a163=byid[163];smap=groups['SMAP']
    src_intro=f"""<h3>同一类现象能解释多少文件</h3>
<p><b>优先检查 GHL 和 SVDB。</b> GHL 的 {len(groups['GHL'])} 条全部低于 50%，首尾覆盖 {fmt(pooled(groups['GHL'],'edge'))}%，中段降到 {fmt(pooled(groups['GHL'],'middle'))}%。原始幅值与差分的跨通道极值也很少命中，应检查通道关系、运行状态和低频偏移。SVDB 的中段反而好于边缘。其 112 号文件 17 次事件只命中 2 次，单纯延长已有报警难以找回其余事件。</p>
<p><b>平均值会掩盖个例退化。</b> SMAP 的平均差只有 {diff(smap):+.3f} 个百分点，但 163 号文件从 TRACE 的 {fmt(a163['trace']['vus'])}% 降到 MR 的 {fmt(a163['mr']['vus'])}%，同一预算下异常点从 {a163['trace']['hit_points']} / 186 降至 {a163['mr']['hit_points']} / 186。两套权重都使用六尺度输入，不能仅凭这组差异认定内部下采样导致了退化。Exathlon 的 25 条均高于 50%，但 MR 仍比 TRACE 低 {abs(diff(groups['Exathlon'])):.2f} 个百分点，新规则应同时检查已经表现好的序列。</p>"""
    if ab:
        single=read(ROOT/'analysis50'/'ablate.json')['rows']
        def raw(item,model='mr22000'):return single[item['file']]['values'][model]['raw']
        aux=byid[70]
        low=[r for r in records if r['tier']<4]
        losses=[r for r in low if ab[r['file']]<0]
        crossing=[r for r in losses if raw(r)>=.5]
        src_intro+=f"""<p><b>区分输入融合造成的损失与单尺度已经存在的困难。</b> 固定 MR 22k，{len(low)} 条低分文件中有 {len(losses)} 条在六尺度下低于单尺度，仅 {len(crossing)} 条从单尺度至少 50% 跌到了 50% 以下。以 070_SMD 为例，固定权重只改变外部尺度，VUS-PR 从 {fmt(raw(aux))}% 降到 {fmt(aux['mr']['vus'])}%，应检查粗尺度分数与短期变化是否冲突。相比之下，163_SMAP 在单尺度下 MR 只有 {fmt(raw(a163))}%，TRACE 已有 {fmt(raw(a163,'trace16000'))}%。这个案例的主要差距在外部融合前就已存在，无法用关闭多尺度输入来解释或消除。</p>"""
    details=[]
    for t in records:
        m=t['mr'];u=t['trace'];i=t['tier'];name=escape(t['file']);dname=name.lower()
        vals=[name.split('_id_')[0],str(i),fmt(m['vus']),fmt(u['vus']),f'{delta(t)*100:+.2f}']+([f"{ab[t['file']]:+.2f}"] if ab else [])+[f"{t['n_pos']:,} / {t['n']:,}",f"{m['events_hit']:,} / {t['n_events']:,}",fmt(m['coverage']),fmt(m['edge']['rate']),fmt(m['middle']['rate']),fmt(m['top_fp_rate']),fmt(t['level']['coverage']),fmt(t['diff']['coverage']),f"{t['max_length']:,}",name]
        details.append(tr(vals,f'data-tier="{i}" data-name="{dname}"'))
    cols=['编号 · 来源','组','MR ↑','TRACE ↑','MR − TRACE ↑']+(['MR 六尺度 − 单尺度 ↑'] if ab else [])+['异常点 / 长度','命中 / 事件','MR 覆盖 ↑','首尾 ↑','中段 ↑','前 K 正常 ↓','幅值覆盖 ↑','差分覆盖 ↑','最长事件','完整文件名']
    lookup=table('VUS-PR 和覆盖均为百分数，差值为百分点。— 代表没有符合分段条件的事件。',cols,details)
    options=''.join(f'<option value="{i}">{i} · {s}</option>' for i,s in TIERS.items())
    end=f"""<details class="fc50-all"><summary>检索 180 条具体案例与排查顺序</summary>
<div class="fc50-control"><select aria-label="诊断队列"><option value="">全部队列</option>{options}</select><input aria-label="搜索编号、来源或文件名" placeholder="例如 051 或 SMAP" type="search"><output aria-live="polite">180 条</output><a href="TRACE与多分辨率TRACE评测.html#cases">查看原始通道与分数图</a></div>
<p class="note">每组按单条缺口从大到小排列，缺口相同时按编号排列。向右滚动可查看输入特征诊断和完整文件名。</p>
{lookup}</details>
<details><summary>复算诊断和阅读限制</summary>
<p>输入为 180 个正式文件清除观测缺失行后的数据。逐条核验原 CSV、标签数组与两份逐点分数数组的 SHA-256，并对照回执中记录的权重摘要。只读取已完成的正式 VUS-PR 表。使用队列分组和 5% 误报预算仅作离线诊断，VUS-PR 仍依照官方评分程序计算。没有用测试标签决定任一模型输入或预测分数。</p>
<p>每文件每个信号取正常点中第 ⌊正常点数 / 20⌋ 大的分数为诊断阈值。并列时按文件名 SHA-256 前 8 个字节的大端整数初始化 PCG64，打乱全部位置并按该次序取足正常点预算。用同一阈值和次序检查异常点。事件为连续正标签段，至少命中一点即计一次。长度 L ≥ 4 时首尾各取 ⌊L / 4⌋ 点，其余计入中段。短于 4 点的事件只从这两项分段统计中排除。前 K 名正常占比对第 K 名处的并列取均匀随机打破并列时的期望。</p>
<p>幅值诊断将每通道减全文件均值并除以总体标准差，零方差通道置零，再取每个时刻各通道绝对值的最大值。差分诊断对每通道相邻点之差执行同样的变换，并在开头补零。两者只度量原始输入中是否仍有容易观测的变化，覆盖率不能当作 VUS-PR 改进。事件症状与成因假设需要独立数据复核。</p>
<p>本目录的 <a href="fc50.py">fc50.py</a> 负责诊断和制图，<a href="fc50.json">fc50.json</a> 保存每条序列的计数、比例及校验值。运行 <code>python -B experiments/run.py fc50 --recompute</code> 可从原始观测与分数重算，缺省只重建片段。</p></details>{JS}</section>"""
    if not ref:
        end=end.replace('<a href="TRACE与多分辨率TRACE评测.html#cases">查看原始通道与分数图</a>','')
    return prefix+shared+issue+plots+src_intro+source+end

if __name__=='__main__':
    if '--recompute' in sys.argv or not CACHE.exists():build()
    section=render()
    assert section.count('data-tier=')==180 and section.count('<svg ')==3
    save(FRAG,section)
    print('Verified 180 paired files and rendered',FRAG.name)
