"""Exathlon post-hoc adjudication, fixed predictions only. Never called by inference."""
from __future__ import annotations
from pathlib import Path
from collections import defaultdict, Counter
from statistics import fmean
import gzip, json, sys, math
import numpy as np
from fc50 import ROOT,DATA,read,sha,save,fmt,curve,table,tr,SUMS
REF=ROOT/'references/failure-analysis'
AUTH=ROOT/'references/cases/timercd'
CACHE=ROOT/'ex50.json'
NAMES={'author':'TimeRCD','trace':'TRACE 16k','mr':'MR 22k'}
COLORS={'author':'#73458c','trace':'#1f668d','mr':'#0e6d62'}
PARTS=('first','middle','last')
BINS=('before','after','ends','other')
def group(seq,fn):
    d=defaultdict(list)
    for r in seq:d[fn(r)].append(r)
    return list(d.values())
def rate(x):return [int(len(x)),int(x.sum())]
def quantile(a):return [float(x) for x in np.quantile(a,[.1,.5,.9,.95,.99,1])]
def score_ranks(a,normal):
    return (np.searchsorted(normal,a,'left')+np.searchsorted(normal,a,'right'))*(50./len(normal))
def measure(a,y,events,tie,phase,where,topvol):
    assert a.ndim==1 and len(a)==len(y) and np.isfinite(a).all()
    ref=np.sort(a[~y])
    ranks=score_ranks(a,ref)
    row=dict(array_sha=sha(a.tobytes()),normal=quantile(ref),positive=quantile(a[y]),
             normal_peak=int(np.argmax(np.where(y,-np.inf,a))),phase_medians=[float(np.median(a[phase==s])) for s in range(3)],
             budgets={},events=[])
    # Out-of-order pairs are interpretable as rank errors, not additive VUS losses.
    wrong=(1-ranks[y]/100).sum()*len(ref)
    bins=[]
    for u in range(4):
        part=np.sort(a[where==u])
        frac=float(((1-score_ranks(a[y],part)/100).sum()*len(part))/wrong) if len(part) and wrong>0 else 0.
        bins.append(frac)
    row['wrong_pairs']=float(wrong);row['pair_shares']=bins
    if wrong>0:assert abs(sum(bins)-1)<1e-7
    for l,h in events:
        v=[a[l:h][phase[l:h]==s] for s in range(3)]
        q=[ranks[l:h][phase[l:h]==s] for s in range(3)]
        row['events'].append(dict(left=l,right=h,med=[float(np.median(w)) for w in v],
                                  centile=[float(np.median(w)) for w in q]))
    for b in (5,1):
        k=len(ref)*b//100
        cut=ref[-k]
        equal=tie[(a==cut)&~y]
        need=k-int(((a>cut)&~y).sum())
        alarm=(a>cut)|((a==cut)&(tie>=np.sort(equal)[-need]))
        fp=alarm&~y
        assert fp.sum()==k
        longruns=sorted([(int(r-l),int(l),int(r))for l,r in np.flatnonzero(np.diff(np.r_[0,fp,0])).reshape(-1,2)],reverse=True)
        matched=0
        for j,(l,h) in enumerate(events):
            count=rate(alarm[l:h])
            row['events'][j][str(b)]=dict(total=count,parts=[rate(alarm[l:h][phase[l:h]==s]) for s in range(3)])
            matched+=int(count[1]>0)
        row['budgets'][str(b)]=dict(thr=float(cut),n_alarm=int(alarm.sum()),alarm_pos=rate(alarm[y]),touched=[len(events),matched],
                                 parts=[rate(alarm[phase==s]) for s in range(3)],
                                 fp=int(k),bins=[rate(alarm[where==u]) for u in range(4)],topvol=rate(alarm[topvol]),runs=longruns[:5])
        assert sum(c[1] for c in row['budgets'][str(b)]['bins'])==k
        assert sum(c[1] for c in row['budgets'][str(b)]['parts'])==row['budgets'][str(b)]['alarm_pos'][1]
    return row
def load(t):
    p=AUTH/(Path(t['file']).stem+'.npz')
    with np.load(p,allow_pickle=False) as z:
        a=z['score']
    assert sha(a.tobytes())==t['models']['author']['array_sha']
    return {'author':a,**{key:curve(key,dict(file=t['file'],n=t['n'],score_sha256=t['models'][key]['array_sha'])) for key in SUMS}}
def build():
    import pandas as pd
    meta=read(ROOT/'case_assets/reference.json')['cases']
    old={r['file']:r for r in json.loads(gzip.decompress((REF/'diagnostics/series-diagnostics.json.gz').read_bytes())) if r['protocol']=='tsb'}
    matrices={r['file']:r for r in json.loads(gzip.decompress((REF/'diagnostics/exathlon-exact-matrices.json.gz').read_bytes()))}
    rows={k:{r['file']:r for r in read(path)['series']} for k,path in SUMS.items()}
    records=[]
    for t in sorted((r for r in meta if r['suite']=='tsb' and r['dataset']=='Exathlon'),key=lambda r:r['file']):
        name=t['file'];csv=DATA/name
        assert sha(csv.read_bytes())==t['source_sha256']
        frame=pd.read_csv(csv)
        frame=frame.loc[frame.drop(columns='Label').notna().all(axis=1)]
        y=frame.pop('Label').to_numpy('uint8')
        assert sha(y.tobytes())==t['label_sha256']
        y=y.astype(bool);n=len(y); events=np.flatnonzero(np.diff(np.r_[0,y,0])).reshape(-1,2).tolist()
        assert events==t['events'] and n==t['n']
        x=np.ascontiguousarray(frame.to_numpy(dtype='<f4'))
        shape=np.asarray(x.shape,dtype='<i8').tobytes()
        digest=sha(shape+x.tobytes())
        assert digest==matrices[name]['matrix_sha256'] and np.isfinite(x).all()
        exact64=sha(shape+np.ascontiguousarray(frame.to_numpy(dtype='<f8')).tobytes())
        source=read(REF/'assets/cases'/('tsb--'+Path(name).stem+'.json'))
        npz=AUTH/(Path(name).stem+'.npz')
        assert sha(npz.read_bytes())==source['author_npz_sha256']
        with np.load(npz,allow_pickle=False) as z:
            assert np.array_equal(z['source_rows'],frame.index) and np.array_equal(y,z['label'])
            a=z['score']
            assert sha(a.tobytes())==source['author_score_sha256']
        signals={'author':a,**{k:curve(k,rows[k][name]) for k in SUMS}}
        vx=np.abs(np.diff(x,axis=0,prepend=x[:1]))
        eps=1e-7*np.maximum(1,np.max(np.abs(x[~y]),axis=0))
        p99=np.quantile(vx[(~y)&np.r_[False,~y[:-1]]],.99,axis=0)
        vol=np.max(np.minimum(100,vx/np.maximum(p99,eps)),axis=1)
        topvol=(~y)&(vol>np.quantile(vol[~y],.9))
        tie=np.random.Generator(np.random.PCG64(int.from_bytes(bytes.fromhex(sha(name.encode()))[:8],'big'))).permutation(n)
        phase=np.full(n,-1)
        where=np.full(n,3)
        where[:512]=where[-512:]=2
        for left,right in events:
            phase[left:right]=np.arange(right-left)*3//(right-left)
            where[max(0,left-512):left]=0
            where[right:right+512]=1
        where[y]=-1
        assert all(x[0]-z[1]>=1024 for z,x in zip(events,events[1:]))
        models={k:measure(v,y,events,tie,phase,where,topvol) for k,v in signals.items()}
        for key in NAMES:
            models[key]['vus']=t['author']['vus_pr'] if key=='author' else rows[key][name]['metrics']['VUS-PR']
        for b,j in [('1',0),('5',1)]:
            assert models['author']['budgets'][b]['alarm_pos']==old[name]['results']['TimeRCD']['positive_counts_at_1_5_10pct'][j]
        assert models['author']['budgets']['5']['parts']==[old[name]['results']['TimeRCD']['rates_at_5pct'][k] for k in ('early','middle','late')]
        records.append(dict(file=name,num=name[:3],n=n,events=events,c=x.shape[1],label=t['label_sha256'],csv=t['source_sha256'],
                            raw=digest,raw64=exact64,models=models))
    assert len(records)==25 and sum(map(lambda r:len(r['events']),records))==106
    clusters=group(records,lambda r:(r['raw'],r['label']))
    for fn in [lambda r:r['csv'],lambda r:r['raw'],lambda r:r['raw64']]+[lambda r,k=k:r['models'][k]['array_sha'] for k in NAMES]:
        assert group(records,fn)==clusters
    groups=[[r['num'] for r in g]for g in clusters]
    out=dict(records=records,duplicates=groups,n_labels=len(group(records,lambda r:r['label'])))
    save(CACHE,json.dumps(out,ensure_ascii=False,separators=(',',':'),allow_nan=False))
    return out
def totals(rows,k,b):
    d=[r['models'][k]['budgets'][str(b)] for r in rows]
    def comb(fn):
        v=[fn(t) for t in d]; n=sum(a for a,c in v); hit=sum(c for a,c in v)
        return (hit,n,hit/n if n else 0.)
    bins=[comb(lambda t:t['bins'][u]) for u in range(4)]
    return dict(n=len(rows),vus=fmean(r['models'][k]['vus'] for r in rows),events=comb(lambda t:t['touched']),
                pos=comb(lambda t:t['alarm_pos']),phase=[comb(lambda t:t['parts'][u]) for u in range(3)],bins=bins,
                fp=sum(t['fp'] for t in d),volatile=comb(lambda t:t['topvol']))

def chart(t,scores):
    """Raw temporal envelopes and phase-wise rank heatmap for the same three fixed models."""
    n=t['n'];ev=t['events'];cols=['TimeRCD','TRACE 16k','MR 22k']
    x=lambda u:78+1120*u/n
    lines=[f'<svg viewBox="0 0 1220 492" role="img" aria-label="{t["num"]} 三模型分数及阈值"><title>原始分数与真实区间</title>']
    for j,(l,r) in enumerate(ev):
        lines.append(f'<text x="{x((l+r)*.5):.2f}" y="18" text-anchor="middle">#{j+1}</text>')
    for i,(k,z) in enumerate(scores.items()):
        bot=152+148*i
        top=bot-102
        mx=1.03*float(z.max())
        y=lambda value:bot-102*value/mx
        row=t['models'][k]; b=row['budgets']
        for l,r in ev:
            lines.append(f'<rect x="{x(l):.2f}" y="{top}" width="{x(r)-x(l):.2f}" height="102" fill="#f7dcd2"/>')
        lines.append(f'<text x="78" y="{top-11}" fill="{COLORS[k]}" font-weight="600">{NAMES[k]}　VUS-PR {fmt(row["vus"])}%</text><text x="1198" y="{top-11}" text-anchor="end">5% 线 {b["5"]["thr"]:.4g}　1% 线 {b["1"]["thr"]:.4g}</text>')
        for v in [0,mx*.5,mx]:
            lines.append(f'<path d="M78 {y(v):.2f}H1198" stroke="#ccd8dd"/><text x="69" y="{y(v)+5:.2f}" text-anchor="end">{v:.3g}</text>')
        points={0,n-1}
        edges=np.linspace(0,n,721,dtype=np.int64)
        for l,r in zip(edges[:-1],edges[1:]):
            w=z[l:r];points.update([int(l+w.argmax()),int(l+w.argmin())])
        poly=' '.join(f'{x(v+.5):.1f},{y(z[v]):.1f}'for v in sorted(points))
        lines.append(f'<polyline points="{poly}" fill="none" stroke="{COLORS[k]}" stroke-width="1.35" stroke-linejoin="round"/>')
        for budget,color in [('1','#ac4437'),('5','#59646f')]:
            val=b[budget]['thr']
            lines.append(f'<path d="M78 {y(val):.2f}H1198" stroke="{color}" stroke-width="1.5" stroke-dasharray="6 4"/>')
    for i in range(9):
        coord=int((n-1)*i/8)
        lines.append(f'<text x="{x(coord):.1f}" y="478" text-anchor="{["start","middle","end"][0 if i==0 else 2 if i==8 else 1]}">{coord:,}</text>')
    lines.append('</svg>')
    return '<div class="ex50svg">'+''.join(lines)+'</div>'
def heat(t):
    out=[]
    for j,ev in enumerate(t['models']['mr']['events']):
        cells=[f"#{j+1}　{ev['left']:,}–{ev['right']-1:,}"]
        for k in NAMES:
            e=t['models'][k]['events'][j]
            for i,p in enumerate(e['centile']):
                color='#f7dad3' if p<95 else '#f9eccd' if p<99 else '#d9ede8'
                cells.append(f'<span class="ex50value" style="background:{color}">{p:.2f}<small>{e["med"][i]:.4g}</small></span>')
        out.append(tr(cells))
    th=''.join(f'<th colspan="3">{v}</th>'for v in NAMES.values())
    sub='<th>早</th><th>中</th><th>晚</th>'*3
    return f"""<div class="box"><table class="paper ex50heat"><caption>同一事件由左向右读。大字是相对本模型正常点的百分位，小字是对应阶段的原始分数中位数。浅红低于第 95 百分位，浅黄介于第 95 和第 99 百分位，浅绿达到第 99 百分位。</caption><thead><tr><th rowspan="2">事件 · 起止点</th>{th}</tr><tr>{sub}</tr></thead><tbody>{''.join(out)}</tbody></table></div>"""
def counts(t):
    lines=[]
    for j,e in enumerate(t['models']['mr']['events']):
        m=[t['models'][k]['events'][j]for k in NAMES]
        lines.append(tr([str(j+1),f"{e['right']-e['left']:,}"]+[f"{ev[b]['total'][1]:,}" for b in ('5','1') for ev in m]+[' / '.join(str(v[1]) for v in e['5']['parts'])]))
    return table('命中点数　最后一列是 MR 在 5% 误报预算下三个阶段各自命中的点数。',['事件','长度']+[f'{v} · {b}%'for b in ('5','1')for v in NAMES.values()]+['MR 早 / 中 / 晚 ↑'],lines)
def optional_chart(t):
    # Public receipts intentionally omit full-length private curves.
    try:
        scores=load(t)
    except FileNotFoundError:
        return "<p>精确逐点分数未随归档分发。下方保留各事件与各阶段的实测统计。</p>"
    return chart(t,scores)
def example(t):
    title='第 7、8 次事件的分数明显衰减' if t['num']=='199' else '第 3 次事件直到文件末端，中后段大面积漏检'
    lines=[];fplines=[]
    for k,name in NAMES.items():
        r=t['models'][k];v=r['normal'];z=r['positive']
        runs=r['budgets']['5']['runs']
        lines.append(tr([name,*[f'{x:.5g}'for x in (v[1],v[3],v[4],v[5],z[1],z[5])],*[fmt(r['budgets'][b]['alarm_pos'][1]/r['budgets'][b]['alarm_pos'][0]) for b in ('5','1')]]))
        for b in ('5','1'):
            d=r['budgets'][b];long,a,h=d['runs'][0]
            fplines.append(tr([name,b+'%',str(d['fp']),*[str(count[1])for count in d['bins']],str(d['topvol'][1]),f'{a:,}–{h-1:,}（{long:,} 点）']))
    summary=table('分数分布　原始分数只在本模型内解释。P95、P99 采用线性分位数，与取足固定误报点数的离散阈值可能略有不同。',['模型','正常 P50','正常 P95','正常 P99','正常最高','异常 P50','异常最高','5% 覆盖 ↑','1% 覆盖 ↑'],lines)
    fp=table('正常误报的时间位置　前四类互斥，另列的高波动点可与它们重叠。',['模型','预算','误报数','事件前','事件后','序列首尾','其他位置','其中高波动','最长连续误报'],fplines)
    if t['num']=='199':
        blurb="""<p><b>事件被发现，排名仍然偏低。</b> 在 5% 误报预算下，MR 命中了全部 9 起事件，却漏掉 3,258 个异常点。第 7、8 起合计占其中 2,881 个。第 7 起的 649 个中段点全部漏掉，中位分数只有 0.276，处在正常分数的第 88.59 百分位。相同位置上 TRACE 和 TimeRCD 的中位分数都高于各自正常分数的第 99 百分位。</p>
<p><b>正常分数的高尾也在挤占报警位置。</b> MR 的异常中位分数为 1.099，低于其正常 P99 的 1.526。误报预算降到 1% 时，覆盖率从 79.77% 降至 17.12%，第 7、9 起完全消失，第 2、3 起分别只剩 6 点和 1 点。TRACE 仍覆盖 90.96%，TimeRCD 为 96.71%。单独抬高所有输出或改变报警阈值都无法修复这些逆序。</p>
<p>MR 的最高正常分数在第 129,087 点，位于序列末端。即使去掉边界现象的解释，5% 预算下仍有 3,978 / 5,654 个正常误报远离事件边界和序列首尾，最长一段连续误报长达 993 点。按异常与正常点两两配对，正常分数超过异常分数的逆序中，71.69% 来自这些其他位置。正常高分包含持续高分段，不能全部归因于孤立尖峰。</p>"""
    else:
        blurb="""<p>MR 在 5% 预算下的 1,119 个漏点中，1,113 个来自第 3 起事件。早、中、晚三段的分数中位数由 1.382 降到 0.604 和 0.398，后两段低于 0.804 的分数线。1% 预算下三起事件仍各有命中，但全部晚段均未覆盖。</p>
<p>MR 在 5% 预算下的 1,881 个误报里有 962 个紧跟事件结束。预算缩到 1% 后，376 个误报中有 258 个出现在首尾区，最高正常分数在第 100 点。这个文件更值得复查序列开头和尾窗上下文，199 号则还要处理远离边界的连片误报。</p>"""
    return f"""<h3>{t['num']}　{title}</h3>{blurb}{optional_chart(t)}{heat(t)}{summary}{fp}<details><summary>逐事件命中点数 · {t['num']}</summary>{counts(t)}</details>"""

def render():
    if not CACHE.exists():return ''
    data=read(CACHE);rows=data['records']
    refs={r['num']:r for r in rows}
    groups=group(rows,lambda r:r['raw'])
    distinct=[g[0] for g in groups]
    official=[];signatures=[];fps=[]
    for name,g in [('25 文件',rows),('10 组去重',distinct)]:
        for b in ('5','1'):
            for key,title in NAMES.items():
                v=totals(g,key,b)
                official.append(tr([name,b+'%',title,fmt(v['vus']),f"{v['events'][0]} / {v['events'][1]}",fmt(v['pos'][2]),*[fmt(q[2]) for q in v['phase']]]))
                if g is rows:
                    fps.append(tr([title,b+'%',f"{v['fp']:,}",*[fmt(u[0]/v['fp']) for u in v['bins']],fmt(v['volatile'][0]/v['fp'])]))
    for g in groups:
        r=g[0]
        signatures.append(tr(['、'.join(t['num'] for t in g),f"{r['n']:,} × {r['c']}",str(len(r['events'])),*[fmt(r['models'][k]['vus']) for k in NAMES],r['raw'][:10],r['label'][:10]]))
    stats=table('两个正常误报预算下的命中与持续性　VUS-PR 是文件均值，覆盖率按对应位置的异常点总数加权，单位均为 %。',['计数','误报预算','模型','VUS-PR ↑','命中事件 ↑','覆盖率 ↑','早段 ↑','中段 ↑','晚段 ↑'],official)
    fingerprint=table('10 组观测矩阵　摘要为 SHA-256 前 10 位，完整值与三模型分数摘要见 ex50.json。',['相同观测及标签的文件编号','时间 × 通道','事件数','TimeRCD ↑','TRACE ↑','MR ↑','观测','标签'],signatures)
    geog=table('正式 25 文件　每一类占全部误报的百分比。对每个模型分别计算，列末高波动为额外的重叠统计。',['模型','预算','误报点数','事件前','事件后','序列首尾','其他位置','其中高波动'],fps)
    style="""<style>
#ex50 .ex50svg{overflow-x:auto;margin:1.2em 0}
#ex50 .ex50svg svg{display:block;width:100%;min-width:880px;max-width:1300px;margin:auto;font-size:15px;color:#273e48;font-family:Cambria,"Microsoft YaHei",sans-serif}
#ex50 .ex50heat td,#ex50 .ex50heat th{text-align:center;padding:3px}
#ex50 .ex50heat td:first-child,#ex50 .ex50heat th:first-child{text-align:left}
#ex50 .ex50value{display:block;padding:.35em .18em;min-width:68px;font-size:16px;font-weight:600}
#ex50 .ex50value small{display:block;font-weight:400;color:#384853}
#ex50 details{margin:1.1em 0}#ex50 summary{cursor:pointer;color:#15516b;font-weight:600}
#ex50 h3{margin-top:1.8em}#ex50 code{overflow-wrap:anywhere}
</style>"""
    return f"""<section id="ex50">{style}<h2>Exathlon 专项　识别到事件，为什么分数仍低</h2>
<p>你圈出的 8 条对应 <b>两条不同的观测轨迹</b>。182、186、197、200 与 176、180 完全相同。188、190、198、199 也是同一条轨迹。每组的观测值、真实标签、三模型各自的逐点分数全部一致。下文以 182 与 199 为代表。</p>
<p>官方 25 文件包含 10 份不同的观测矩阵、8 套不同的标签、10 个不同的观测与标签组合。去重后事件由 106 起变为 43 起。10 组输入输出可区分，不能据此证明它们在统计上相互独立。两组重复轨迹共占 10 / 25 个文件，使两组 MR 相对 TRACE 的差异在整个 180 文件均值中贡献 −1.1849 个百分点。去重只用于诊断，正式结果保留全部 25 个文件。</p>
<p><b>退化集中在异常后半段和高分误报。</b> 同为 5% 误报预算，三个模型都命中 106 起事件，MR 覆盖率却从早段的 95.28% 降至晚段的 79.28%。收紧至 1% 后，MR 的晚段仅覆盖 33.71%，TRACE 仍为 80.16%，TimeRCD 为 94.45%。本节按旧报告将每个事件分为三等段，前文的普查采用首尾各四分之一，两处中段定义不同。</p>
{stats}
<details><summary>查看重复文件、三模型分数和 25 文件误报分布</summary>{fingerprint}{geog}</details>
<p class="note">下图横轴为从零开始的保留行号。浅橙为真实事件。纵轴是各模型原始分数，灰虚线和红虚线分别对应 5% 和 1% 预算。同一条线的高度可以跨时间比较，跨模型时请看正常分位与覆盖率。对 720 个等宽区间保留最小、最大值，所有统计均用全长数组。</p>
{example(refs['199'])}
<details open><summary>另查 182、186、197、200 的共同轨迹</summary>{example(refs['182'])}</details>
<h3>优先验证的两个原因</h3>
<p>第一，检查精细尺度已经给出高分，融合却稀释持续区间的情况。若单尺度的事件中段也偏低，就要进一步检查窗口内归一化、稳定状态和历史参考的表达。第二，在正常期单独分析多个尺度是否同步给出高分。短时极值和长时间连片高分的干预目标不同，应同时检查误报峰高与跨度。以上统计只定位了排名出错的位置，无法单独证明网络内部的具体原因。所有候选一律由独立开发数据选择，不根据这两组标签定阈值、调整权重或替换分数。</p>
<details><summary>复算定义和三套原始分数的出处</summary>
<p>读取正式 CSV，按有效行保留观测和标签。对形状和有序的 float32 观测矩阵计算 SHA-256，并核对 float64 矩阵、原始 CSV、标签及各模型分数的摘要。旧报告保留的 TimeRCD 全长数组位于 <code>references/cases/timercd/*.npz</code>，核对 12 月 1 日报告的数组摘要、容器摘要及事件统计。TRACE 与 MR 分数分别读自 <code>tsb/trace/16000/viewer</code> 和 <code>tsb/mr/22000/viewer</code>。</p>
<p>每个文件的正常点误报数固定为正常点数乘预算向下取整，同分处理与前文一致。事件第 j 点从 0 计，按 ⌊3j / L⌋ 划分早、中、晚，L 为事件长度。对任一点，正常分位等于正常点中较低的比例加上相等比例的一半，再乘 100。逆序按正常点超过异常点计一次、相等计半次。逆序份额描述次序，不是对官方 VUS-PR 的线性分解。</p>
<p>以本次推理步长 512 为诊断距离，正常点按事件前 512 点、事件后 512 点、余下的序列最初或最后 512 点、其他位置归类。高波动沿用旧报告定义，对各通道绝对差分除以该通道连续正常差分的第 99 百分位数，分母至少为 10⁻⁷ × max(1, 最大正常绝对值)，比值截断到 100。跨通道最大值严格超过正常第 90 百分位时记为高波动。标签与定位距离只用于诊断。</p>
<p>见 <a href="ex50.py">ex50.py</a> 和 <a href="ex50.json">ex50.json</a>。在本目录运行 <code>python -B experiments/run.py ex50 --recompute</code>，逐个核验 25 对原始观测及三组模型输出并重建图表。</p></details>
</section>"""
if __name__=='__main__':
    if '--recompute' in sys.argv or not CACHE.is_file():build()
    section=render()
    assert section.count('<svg ')==2 and section.count('class="ex50value"')==108
    save(ROOT/'ex50.html',section)
    print('Paired Exathlon audit verified')
