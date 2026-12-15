"""Post hoc paired score and persistence diagnostics on immutable TRACE/MR six-scale scores."""
from __future__ import annotations
import collections, gzip, json, math, statistics, sys
from pathlib import Path
import numpy as np
from fc50 import ROOT,read,save,curve,sha,table,tr,fmt,SUMS
CACHE=ROOT/'persistence.json'
AUTH=ROOT/'references/failure-analysis/diagnostics/all-matrices.json.gz'
NAMES={'trace':'TRACE 16k','mr':'MR 22k'}
LENS=[(1,2),(3,31),(32,127),(128,511),(512,2047),(2048,None)]
def box(L):return next(i for i,(a,b) in enumerate(LENS) if L>=a and (b is None or L<=b))
def rank(a,norm):
    x=np.sort(a[norm])
    return (np.searchsorted(x,a,'left')+np.searchsorted(x,a,'right'))*(.5/len(x))
def alarm(a,y,tie,p):
    normal=a[~y]
    k=len(normal)*p//100
    v=np.partition(normal,-k)[-k]
    z=tie[(a==v)&~y]
    need=k-int((normal>v).sum())
    hit=(a>v)|((a==v)&(tie>=np.partition(z,-need)[-need]))
    assert int(hit[~y].sum())==k
    return hit
def longest(mask):
    a=np.flatnonzero(np.diff(np.r_[0,~mask,0])).reshape(-1,2)
    return int(np.max(a[:,1]-a[:,0],initial=0))
def build():
    refs={r['file']:r for r in read(ROOT/'case_assets/reference.json')['cases'] if r['suite']=='tsb'}
    refs32={r['file']:r for r in json.loads(gzip.decompress(AUTH.read_bytes())) if r['protocol']=='tsb'}
    prior={r['file']:r for r in read(ROOT/'fc50.json')['records']}
    rows={k:{r['file']:r for r in read(path)['series']} for k,path in SUMS.items()}
    records=[]
    for i,(name,r) in enumerate(sorted(refs.items())):
        y=np.zeros(r['n'],bool)
        for l,h in r['events']:y[l:h]=True
        y_sha=sha(y.astype('uint8').tobytes())
        assert y_sha==r['label_sha256']==refs32[name]['label_sha256']
        assert r['source_sha256']==rows['mr'][name]['source_sha']==rows['trace'][name]['source_sha']==prior[name]['source_sha']
        z={k:curve(k,rows[k][name]) for k in NAMES}
        q={k:rank(a,~y) for k,a in z.items()}
        seed=int.from_bytes(bytes.fromhex(sha(name.encode()))[:8],'big')
        tie=np.random.Generator(np.random.PCG64(seed)).permutation(len(y))
        pred={f'{k}{p}':alarm(z[k],y,tie,p)for k in NAMES for p in (1,5)}
        r0=dict(num=name[:3],file=name,source=r['dataset'],raw=r['source_sha256'],matrix=refs32[name]['matrix_sha256'],
                label=y_sha,n=r['n'],events=[],scores={k:rows[k][name]['score_sha256'] for k in NAMES})
        for mask,tag in [(y,'pos'),(~y,'neg')]:
            t,m=(z[k][mask] for k in NAMES); rt,rm=(q[k][mask] for k in NAMES)
            r0[tag]=dict(n=len(t),raw_less=int((m<t).sum()),raw_equal=int((m==t).sum()),rank_less=int((rm<rt).sum()),
                         rank_equal=int((rm==rt).sum()),med_t=float(np.median(t)),med_m=float(np.median(m)),
                         delta=float(np.mean(m-t)),rank_t=float(rt.mean()),rank_m=float(rm.mean()))
        for k in NAMES:assert pred[k+'5'][y].sum()==prior[name][k]['hit_points']
        for idx,(l,h) in enumerate(r['events'],1):
            length=h-l
            cuts=[l,l+(length+2)//3,l+(2*length+2)//3,h]
            seg=[slice(a,b)for a,b in zip(cuts,cuts[1:])]
            e=dict(num=r0['num'],index=idx,start=l,n=length,bin=box(length),parts=list(map(int,np.diff(cuts))),source=r0['source'])
            for k,p in pred.items():
                e[k]=[int(p[s].sum())for s in seg]
                if length>=512:e[k+'_gap']=longest(p[l:h])
            if length>=512:
                for k in NAMES:
                    e[k+'_rank']=[float(np.median(q[k][s]))for s in seg]
                    e[k+'_raw']=[float(np.median(z[k][s]))for s in seg]
            r0['events'].append(e)
        records.append(r0)
        if i%30==29:print(i+1,flush=True)
    assert len(records)==180 and len(events(records))==12196
    assert len(unique(records))==164 and len({r['raw'] for r in records})==164
    for g in grouping(records,lambda r:(r['matrix'],r['label'])):
        assert len({(r['raw'],*r['scores'].values()) for r in g})==1
    d=dict(records=records,checkpoint={k:read(p)['checkpoint_sha256'] for k,p in SUMS.items()},
           manifest={k:sha(p.read_bytes())for k,p in SUMS.items()})
    save(CACHE,json.dumps(d,ensure_ascii=False,separators=(',',':'),allow_nan=False))
    return d
def grouping(items,fn):
    groups=collections.defaultdict(list)
    for item in items:groups[fn(item)].append(item)
    return list(groups.values())
def unique(items):return [g[0] for g in grouping(items,lambda r:(r['matrix'],r['label']))]
def ratio(a,b):return a/b if b else None
def events(rows,minlen=0):return [e for r in rows for e in r['events'] if e['n']>=minlen]
def points(rows,tag,k):
    return ratio(sum(r[tag][k] for r in rows),sum(r[tag]['n'] for r in rows))
def macro(rows,tag,k):return statistics.fmean(r[tag][k]for r in rows)
def performance(es,model,p):
    k=model+str(p)
    valid=[e for e in es if e['n']>=3]
    result=dict(n=len(es),touch=sum(sum(e[k])>0 for e in es),coverage=ratio(sum(sum(e[k]) for e in es),sum(e['n'] for e in es)),
                phase=[ratio(sum(e[k][j]for e in valid),sum(e['parts'][j]for e in valid))for j in range(3)],
                gaps=sum(sum(e[k])>0 and e[k][1]==0 for e in valid),
                missed=sum(sum(e[k])==0 for e in es))
    return result
def middle(e,model,p=5):
    return e[model+str(p)][1]/e['parts'][1]
def delta(e,p=5):
    return middle(e,'mr',p)-middle(e,'trace',p)
def stability(es,p):
    # One paired observation per unique file. No point-wise independence assumption.
    files=grouping(es,lambda e:e['num'])
    x=np.array([statistics.fmean(delta(e,p)for e in g)for g in files])
    tags=[g[0]['source'] for g in files]
    tags=np.asarray(tags)
    levels=sorted(set(tags))
    means=np.asarray([np.mean(x[tags==s])for s in levels])
    rem=[np.mean(x[tags!=s])for s in levels]
    rng=np.random.default_rng(17)
    boots=np.mean(rng.choice(x,size=(5000,len(x)),replace=True),axis=1)
    return dict(n=len(files),tags=len(means),d=float(x.mean()),macro=float(means.mean()),lo=float(min(rem)),hi=float(max(rem)),
                ci=list(map(float,np.quantile(boots,[.025,.975]))),lose=int((x<0).sum()),win=int((x>0).sum()))

def length_chart(bins):
    # All models use percentages on 0-100 axes. Give the same space to each length stratum.
    s=['<div class="box"><svg viewBox="0 0 1040 342" role="img" aria-label="各持续长度的中段覆盖率" style="display:block;min-width:810px;max-width:1100px;width:100%;margin:auto;font:15px Cambria,Microsoft YaHei,serif">']
    s.append('<text x="12" y="23">长度 · 事件数</text><text x="208" y="23" fill="#2a5c92">■ TRACE 16k</text><text x="350" y="23" fill="#117064">■ MR 22k</text>')
    for i,p in enumerate((5,1)):
        offset=208+i*427
        s.append(f'<text x="{offset}" y="52">{p}% 正常点误报预算</text>')
        for value in (0,25,50,75,100):
            x=offset+value*3.46
            s.append(f'<path d="M{x} 65V309" stroke="#d3dce1"/><text x="{x}" y="332" text-anchor="middle">{value}%</text>')
        for j,(label,es) in enumerate(bins[1:]):
            y=76+49*j
            if i==0:s.append(f'<text x="12" y="{y+17}">{label} · {len(es):,} 起</text>')
            for axis,(color,key) in enumerate([('#2a5c92','trace'),('#117064','mr')]):
                rate=performance(es,key,p)['phase'][1]
                w=346*rate
                s.append(f'<rect x="{offset}" y="{y+17*axis}" width="{w:.2f}" height="13" fill="{color}"/><text x="{offset+w+5:.1f}" y="{y+12+17*axis}">{fmt(rate,1)}</text>')
    return ''.join(s)+'</svg></div>'
def render():
    if not CACHE.is_file():return ''
    archive=read(CACHE)
    assert archive['manifest']=={k:sha(p.read_bytes())for k,p in SUMS.items()}
    rows=archive['records']
    dedup=unique(rows)
    rest=[r for r in rows if r['source']!='Exathlon']
    long=events(rows,512)
    scope=[('全部文件',rows),('完全去重',dedup),('去除 Exathlon',rest)]
    sources=sorted(grouping(rows,lambda r:r['source']),key=lambda g:(-len(events(g,512)),g[0]['source']))
    score_lines=[];summary=[];rob=[];focus=[]
    for name,g in scope+[(s[0]['source'],s) for s in sources]:
        nq=macro(g,'pos','rank_m')-macro(g,'pos','rank_t')
        score_lines.append(tr([name,str(len(g)),f"{sum(r['pos']['n']for r in g):,}",*[fmt(points(g,t,k))for k in ('raw_less','rank_less')for t in ('pos','neg')],*[fmt(macro(g,'pos',k))for k in ('rank_t','rank_m')],f'{100*nq:+.2f}']))
        es=events(g,512)
        if not es:continue
        inside=[]
        for p in (5,1):
            x,y=[performance(es,k,p)for k in NAMES]
            inside.extend([fmt(x['phase'][1]),fmt(y['phase'][1]),f"{(y['phase'][1]-x['phase'][1])*100:+.2f}"])
            if len(g)>100:
                shared=[e for e in es if sum(e['mr'+str(p)]) and sum(e['trace'+str(p)])]
                summary.append(tr([name,str(p)+'%',str(len(es)),f"{x['touch']} / {y['touch']}",f"{x['gaps']} / {y['gaps']}",*[fmt(v['phase'][1])for v in (x,y)],str(len(shared)),*[fmt(performance(shared,k,p)['phase'][1])for k in NAMES]]))
                if g is not rows:
                    d=stability(es,p)
                    rob.append(tr([name,str(p)+'%',str(d['n']),f"{d['win']} / {d['lose']} / {d['n']-d['win']-d['lose']}",f"{100*d['d']:+.2f}",f"{fmt(d['ci'][0])} 至 {fmt(d['ci'][1])}",f"{d['macro']*100:+.2f}",f"{fmt(d['lo'])} 至 {fmt(d['hi'])}"]))
        y=performance(es,'mr',5)
        focus.append(tr([name,str(len(es)),*inside,fmt(y['phase'][0]),fmt(y['phase'][2]),str(y['gaps']),str(y['missed'])]))
    scales=table('同时刻的相对分数　百分比均指 MR 严格低于 TRACE 的点占比，最后三列单列异常点正常分位的文件均值与差。',['来源','文件','异常点','原分 · 异常','原分 · 正常','分位 · 异常','分位 · 正常','TRACE 分位 ↑','MR 分位 ↑','差（百分点）'],score_lines)
    overview=table('持续事件　斜线两侧依次为 TRACE 和 MR。只要事件内至少有一点报警，即为命中。中段空指已命中但中段无一报警。',['范围','预算','长事件','命中 ↑','中段空 ↓','TRACE 中段 ↑','MR 中段 ↑','共同命中','共同 · T ↑','共同 · MR ↑'],summary)
    bysource=table('按来源看持续事件　只有 12 个来源包含至少 512 点的事件。T 表示 TRACE。差值均按 MR 减 TRACE 计算，单位为百分点。',['范围','事件','5% · T 中 ↑','5% · MR 中 ↑','差 ↑','1% · T 中 ↑','1% · MR 中 ↑','差 ↑','5% · MR 早 ↑','5% · MR 晚 ↑','5% · MR 中段空 ↓','5% · MR 全漏 ↓'],focus)
    sensitivity=table('稳健性　按文件配对的中段覆盖率差，单位为百分点。赢、负、平的参照模型均为 TRACE。',['范围','预算','文件','赢 / 负 / 平','文件均值 ↑','95% 重采样区间','来源均值 ↑','逐一移除来源后的文件均值范围'],rob)
    all_events=events(rows)
    bins=[(f'{l:,}–{h:,}'if h else f'≥ {l:,}',[e for e in all_events if e['bin']==i])for i,(l,h) in enumerate(LENS)]
    length=[]
    for label,es in bins:
        for p in (5,1):
            for k in NAMES:
                a=performance(es,k,p)
                length.append(tr([label,f"{len(es):,}",str(p)+'%',NAMES[k],str(a['touch']),fmt(a['coverage']),*[fmt(v) for v in a['phase']],str(a['gaps']) if es[0]['n']>=3 else '—']))
    lengths=table('持续时间分层　覆盖率按对应位置的点数加权，单位为 %。长度不到 3 点的事件没有可比的早、中、晚段。',['长度','事件','预算','模型','命中 ↑','全段 ↑','早 ↑','中 ↑','晚 ↑','中段空 ↓'],length)
    details=[];shortlist=[]
    for e in sorted(long,key=lambda x:(x['source'],x['num'],x['index'])):
        key=e['num']+' · '+e['source']+' #'+str(e['index'])
        vals=[key,f"{e['start']:,}",f"{e['n']:,}",*[fmt(middle(e,k,p),1) for p in (5,1) for k in NAMES],*[f"{e[k+'5_gap']:,}" for k in NAMES]]
        triple=[' / '.join(str(x) for x in e[q])for q in ('parts','trace5','mr5')]
        details.append(tr(vals+triple))
        if (e['num'],e['index']) in [('115',72),('172',14),('050',1),('139',3),('022',2),('172',13),('030',5),('065',5)]:
            shortlist.append(tr([key,vals[1],*triple,vals[7],vals[8]]))
    examples=table('代表事件　分段三元数依次为早、中、晚。断档为事件内最长连续未报警点数。统一采用 5% 误报预算。',['文件 · 来源 · 事件','起点','三段长度','TRACE 命中 ↑','MR 命中 ↑','T 断档 ↓','MR 断档 ↓'],shortlist)
    full=table('全部持续事件　按来源、编号、事件排列。编号与逐序列案例一致，起点从 0 计。',['事件','起点','长度','5% · T 中 ↑','5% · MR 中 ↑','1% · T 中 ↑','1% · MR 中 ↑','5% · T 断档 ↓','5% · MR 断档 ↓','三段长度','5% · T 命中 ↑','5% · MR 命中 ↑'],details)
    return f"""<section id="persistence">
<h2>其他来源是否也会在异常中途丢失信号</h2>
<p><b>有，而且同一条序列里两种表现可以并存。</b> 排除 Exathlon 后还有 181 起至少 512 点的事件。在 5% 正常点误报预算下，MR 命中 128 起，其中 27 起的中段完全没有报警。6 起在早、晚两段都有报警，中段却全部漏掉。TRACE 有 14 / 116 起命中后中段全空。另一方面，MR 在这 181 起的总体中段覆盖率为 36.41%，高于 TRACE 的 29.26%。两模型都面临持续识别困难，MR 的退化集中在部分文件和时间段。</p>
<h3>先区分分数幅度与异常排序</h3>
<p>在 19,588,816 个同一时刻配对的点上，MR 的原始分数普遍较低。833,218 个异常点中有 75.25% 低于 TRACE，正常点中这一比例反而更高，达到 81.07%。以每个模型在该文件正常点中的分数分布为参照，异常点中 MR 排名更低的只占 43.88%，另有 3.92% 同分。以文件等权计算，MR 的异常点平均正常分位比 TRACE 高 2.76 个百分点。单纯放大输出不会解决排序错误。</p>
<details><summary>查看全部 17 个来源的同点比较</summary>{scales}</details>
<h3>整段命中掩盖了哪些漏报</h3>
<p>PSM 115 的第 72 起，两模型都在早、晚段报警，中间的 1,040 个点均未识别。MR 最长连续漏掉 2,705 点。SWaT 172 的第 14 起持续 35,900 点，MR 仅在晚段命中 163 点，TRACE 仅命中 11 点。但前一事件的 482 个中段点，MR 全部命中，TRACE 全部漏掉。对比同文件相邻事件，有助于区分状态变化与整个来源的分数幅度问题。</p>
<p>MITDB 022 第 2 起、CATSv2 139 第 3 起、GHL 050 第 1 起则是 MR 相对 TRACE 的明显退化。MITDB 030 第 5 起又呈相反方向。优先对比持续区间内的时间位置、通道统计和跨尺度响应，避免给整个来源固定增益或替换模型。</p>
{examples}
<details><summary>逐项查看 287 起长事件及 1% 与 5% 预算下的中段覆盖</summary>{full}</details>
<h3>按事件长度拆开看</h3>
<p>以下使用事件三等分，与 Exathlon 专项一致。512 点对应原尺度的一次推理步长，2,048 点对应一整窗。1 至 2 点的 8,918 起事件只计算全段表现。图中每根条表示中段覆盖率，越高越好。</p>
{length_chart(bins)}
<p>长达一整窗的仅 12 起，其中 SWaT 的单次长事件就有 35,900 点。这一档的点加权结果容易被个别大事件左右。不同来源的采样周期也未必相同，同样的点数不代表相同的现实持续时间。</p>
<details><summary>查看所有长度档的命中与早、中、晚覆盖</summary>{lengths}</details>
{bysource}
<h3>去掉重复记录，结论会怎样变化</h3>
<p>官方 287 起长事件中，5% 预算下 MR 的中段覆盖率略低于 TRACE。按完整观测和标签精确去重后，224 起长事件中 MR 反超。收紧至 1% 时，去重后的点加权结果仍偏向 TRACE。只看两个模型都发现的事件也应同时列出完整事件结果，因为共同命中的集合随预算变化。</p>
{overview}
<details><summary>按文件等权、来源等权和重采样复核</summary>
{sensitivity}
<p>先在每个文件内对各长事件的中段覆盖差等权平均，再在文件或来源间等权平均。每次同时重采样两个模型对应的文件，固定随机种子 17，放回抽样 5,000 次取 2.5% 与 97.5% 分位。移除 Exathlon 后剩余的重复文件均不含长事件。相同来源仍可能相关，区间仅用于敏感性检查。</p></details>
<details><summary>定义、校验和代码</summary>
<p>冻结两模型已发布的六尺度分数。对齐同一文件同一保留行后，统计 MR 严格小于 TRACE 的点数。每个模型的正常分位为低于当前分数的正常点比例，加上同分正常点比例的一半。异常点的文件内平均正常分位等于按并列各计一半的点级 ROC-AUC。比较对象覆盖整个文件，不能把这项诊断直接用于部署校准。</p>
<p>每个模型各取正常分数最高的 ⌊正常点数 × 预算⌋ 个位置，平分处理同前文。每个事件内位置 j 从 0 起，按 ⌊3j / 事件长度⌋ 分段。去重按有序 float32 矩阵、形状和真实标签的 SHA-256 分组，并核对原始 CSV 及两份全长分数摘要，180 条得到 164 组。代码见 <a href="persistence.py">persistence.py</a>，逐文件和事件计数见 <a href="persistence.json">persistence.json</a>。所有诊断仅作事后解释，不参与候选选择。</p></details></section>"""
if __name__=='__main__':
    if '--recompute' in sys.argv or not CACHE.exists():build()
    content=render()
    assert content.count('<svg ')==1 and content.count('id="persistence"')==1
    print('Verified paired persistence report',len(content))
