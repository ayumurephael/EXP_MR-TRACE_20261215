"""Build a self-contained TimeRCD Table 1 panel from complete 68-file runs."""
from pathlib import Path
from statistics import fmean
import json
import math

DIR=Path.cwd()
DS={"MSL":16,"PSM":1,"SMAP":27,"SMD":22,"SWaT":2}
MAIN=("Affiliation-F","F1_T","Standard-F1","VUS-PR")
AUX=("VUS-ROC","AUC-PR","AUC-ROC","Affiliation-P","Affiliation-R","Standard-Precision",
     "Standard-Recall","Precision_T","Recall_T","PA-F1","PA-Precision","PA-Recall")
MODELS={"trace":"TRACE","mr":"Multi-resolution TRACE"}
STEPS=tuple(range(16000,24001,1000))
COLORS={"trace":"#23648c","mr":"#43765b"}
STYLE="""<style>
#timercd .tm-scroll{overflow-x:auto;margin:1rem 0 1.3rem}
#timercd .tm-scroll table{border-collapse:collapse;width:100%;margin:0;min-width:800px;color:#162630;font-variant-numeric:tabular-nums;font-size:15px;line-height:1.5;border-block:2px solid #17232c;white-space:nowrap}
#timercd .tm-scroll th,#timercd .tm-scroll td{padding:.36rem .72rem;text-align:right;font-weight:400;border:none;vertical-align:middle}
#timercd .tm-scroll thead th{font-weight:650;border-bottom:1px solid #819296}
#timercd .tm-scroll .tm-left{text-align:left}
#timercd .tm-scroll .tm-cut{border-left:1px solid #162630}
#timercd .tm-scroll tr.tm-top>*{border-top:1px solid #819296}
#timercd .tm-scroll caption{caption-side:top;margin:0 0 .55rem;color:#162630;text-align:left;font-size:1.01rem}
#timercd .tm-scroll .tm-best,#timercd .tm-best{color:#b11e30;font-weight:700}
#timercd .tm-next{color:#174cb2;text-underline-offset:3px;text-decoration:underline}
#timercd .tm-muted{color:#51656f;font-size:.92em}
#timercd .tm-chart{margin:1rem 0;overflow-x:auto}
#timercd .tm-chart svg{display:block;min-width:550px;width:100%;max-width:1100px;margin:auto}
#timercd .tm-scroll tbody tr:hover{background:#f3f7f6}
#timercd details>summary{cursor:pointer;font-weight:600}
</style>"""

def _label(k):
    return k.replace('_','-')+' ↑'

def _read(p):
    return json.loads(p.read_bytes())

def _load(root):
    out={m:{} for m in MODELS}
    for m,group in out.items():
        for step in STEPS:
            p=Path(root)/"timercd"/m/str(step)/"summary.json"
            if not p.is_file():continue
            r=_read(p)
            if (not r.get('complete') or r.get('count')!=68 or len(r['files'])!=68 or 
                    r['model']!=m or r['step']!=step or r['protocol']!='timercd-M-suffix-six-softplus-v1'):
                raise ValueError(f"Invalid TimeRCD receipt {p}")
            if {k:v['files'] for k,v in r['dataset'].items()}!=DS:
                raise ValueError(f"Invalid TimeRCD counts {p}")
            for k in MAIN+AUX:
                values=[r['dataset'][ds]['metrics'][k] for ds in DS]
                if not math.isclose(fmean(values),r['dataset_equal']['metrics'][k],abs_tol=1e-12):
                    raise ValueError(f"Invalid data-set mean {p} {k}")
            group[step]=r
    return out

def _value(row,metric="VUS-PR"):
    return 100*row['dataset_equal']['metrics'][metric]

def _winner(group):
    return max(group.values(),key=lambda r:(_value(r),-r['step']),default=None)

def winners(root):
    return {m:(r['step'] if (r:=_winner(g)) else None) for m,g in _load(root).items()}

def _cells(values,cols,cut,places=2):
    s=[]
    for i,v in enumerate(values):
        cls=['tm-cut'] if i==cut else []
        if v is None:
            s.append(f'<td class="{" ".join(cls)} tm-muted">—</td>')
            continue
        ranks=sorted(set(round(x,places) for x in cols[i] if x is not None),reverse=True)
        if len(ranks)>1:
            if round(v,places)==ranks[0]:cls.append('tm-best')
            elif round(v,places)==ranks[1]:cls.append('tm-next')
        s.append(f'<td class="{" ".join(cls)}">{v:.{places}f}</td>')
    return ''.join(s)

def _matrix(reference,selected,metrics,caption):
    h=['<div class="tm-scroll"><table><caption>'+caption+'</caption><thead><tr><th class="tm-left" rowspan="2">指标</th><th class="tm-left" rowspan="2">模型</th><th colspan="5" style="text-align:center">Multivariate Datasets</th><th class="tm-cut" rowspan="2">五来源均值 ↑</th></tr><tr>']
    h.extend(f'<th>{k} <span class="tm-muted">({n})</span></th>' for k,n in DS.items())
    h.append('</tr></thead><tbody>')
    for i,metric in enumerate(metrics):
        lines=[]
        if reference:
            line=[float(reference['dataset'][d][metric]) for d in DS]
            lines.append((f'<a href="{reference["paper"]}">TimeRCD [ICML 2026]</a> · 表 1',line+[fmean(line)]))
        for m,rec in selected.items():
            model=MODELS[m]
            if rec is None:
                lines.append((model+' · 待汇总',[None]*6))
            else:
                label=f'{model} · {rec["step"]//1000}k'
                vals=[100*rec['dataset'][d]['metrics'][metric] for d in DS]
                lines.append((label,vals+[_value(rec,metric)]))
        cols=list(zip(*(line for _,line in lines)))
        for j,(name,line) in enumerate(lines):
            h.append('<tr class="tm-top">' if j==0 and i else '<tr>')
            if j==0:h.append(f'<th rowspan="{len(lines)}" scope="rowgroup" class="tm-left">{_label(metric)}</th>')
            h.append('<th class="tm-left" scope="row">'+name+'</th>'+_cells(line,cols,5)+'</tr>')
    return ''.join(h)+'</tbody></table></div>'

def _all(data):
    h=['<div class="tm-scroll"><table><caption>每个检查点的五来源等权均值与按文件等权的补充结果。排名在各架构内部计算。</caption><thead><tr><th class="tm-left">模型</th><th>Step</th>']
    h.extend(f'<th>{_label(k)}</th>' for k in MAIN)
    h.append('<th class="tm-cut">68 文件 VUS-PR ↑</th></tr></thead><tbody>')
    for m,g in data.items():
        rows=[]
        for step in STEPS:
            r=g.get(step)
            rows.append([_value(r,k) for k in MAIN]+[100*r["file_macro"]["metrics"]["VUS-PR"]] if r else [None]*5)
        cols=list(zip(*rows))
        for i,(step,vals) in enumerate(zip(STEPS,rows)):
            h.append('<tr class="tm-top">' if i==0 else '<tr>')
            if i==0:h.append(f'<th rowspan="{len(STEPS)}" scope="rowgroup" class="tm-left">{MODELS[m]}</th>')
            h.append(f'<th scope="row">{step:,}</th>'+_cells(vals,cols,4,4)+'</tr>')
    return ''.join(h)+'</tbody></table></div>'

def _trend(data):
    vals=[_value(row) for group in data.values() for row in group.values()]
    if not vals:return ''
    lo=max(0,math.floor(min(vals)) - 1)
    hi=min(100,math.ceil(max(vals)) + 1)
    def x(step):return 64+76*((step-16000)//1000)
    def y(v):return 193-158*(v-lo)/(hi-lo)
    h=['<div class="tm-chart"><svg viewBox="0 0 704 224" role="img" aria-label="按训练步数绘制 TimeRCD 多变量五来源 VUS-PR 均值，纵轴为百分制，未完成点留空。">',
       '<text x="6" y="17" fill="#162630" font-size="12">VUS-PR ↑ (%)</text>']
    for i in range(5):
        tick=lo+i*(hi-lo)/4
        h.append(f'<path d="M64 {y(tick)}H672" stroke="#d6dedf"/><text x="55" y="{y(tick)+4}" text-anchor="end" fill="#50616b" font-size="11">{tick:.2f}</text>')
    for step in STEPS:
        h.append(f'<text x="{x(step)}" y="212" text-anchor="middle" fill="#50616b" font-size="11">{step//1000}k</text>')
    for m,g in data.items():
        color=COLORS[m]
        p=176 if m=='trace' else 355
        h.append(f'<path d="M{p} 13h20" stroke="{color}" stroke-width="2"/><text x="{p+26}" y="17" fill="{color}" font-size="12">{MODELS[m]}</text>')
        for step,r in g.items():
            v=_value(r)
            if step-1000 in g:
                h.append(f'<path stroke="{color}" stroke-width="1.9" d="M{x(step-1000)} {y(_value(g[step-1000]))} L{x(step)} {y(v)}"/>')
            h.append(f'<circle cx="{x(step)}" cy="{y(v)}" r="3.5" fill="{color}" stroke="white"><title>{MODELS[m]} · {step:,} · {v:.4f}%</title></circle>')
    return ''.join(h)+'</svg></div>'

def render(root):
    data=_load(root)
    chosen={m:_winner(g) for m,g in data.items()}
    ref=_read(DIR/'paper_assets'/'table1.json')
    count=sum(len(g) for g in data.values())
    finals=[]
    for m,g in data.items():
        r=chosen[m]
        state='最佳' if len(g)==len(STEPS) else '暂列第一'
        s=f'{r["step"]//1000}k {state}，VUS-PR 为 <strong>{_value(r):.4f}%</strong>' if r else '等待完整的 68 条序列'
        finals.append(f'{MODELS[m]}（{len(g)}/9）{s}')
    return ''.join([
        '<section id="timercd">', STYLE, '<h2>TimeRCD 论文协议 · 多变量</h2>',
        f'<p>已完成 {count}/18 组。'+'。'.join(finals)+'。</p>',
        '<p>每个检查点先在各来源内部按文件等权，再以五个来源的 VUS-PR 等权均值选出该架构的最高分。同分取更早步数。四项主指标均取自同一检查点。排名来自本测试集的回顾性比较。</p>',
        _matrix(ref,chosen,MAIN,'<i>Table 2.</i> TimeRCD 表 1 的五个多变量来源及四项主指标（%）。括号内为文件数。'),
        '<p class="tm-muted">同一指标每列的<span class="tm-best">最高值</span>用红色粗体，<span class="tm-next">次高值</span>用蓝色下划线。并列按展示精度标记，— 表示尚无完整结果。TimeRCD 的来源得分按论文公布精度引用，最右列由这五个数值计算。</p>',
        _trend(data),_all(data),
        '<details><summary>查看所选检查点的其余十二项指标</summary>',
        _matrix(None,chosen,AUX,'按来源拆分的其余十二项指标（%）。'),'</details>',
        '<p class="tm-muted">先删除缺失行，再按文件名指定的前缀长度截取评分后缀。两种 TRACE 均只读取后缀，按 1、2、4、8、16、32 倍独立构造视图，窗长 2,048，步长 512。窗内用中位数及四分位距归一化，重叠 logits 取均值，插值对齐后做 Softplus 并对六个视图等权平均。评分按 <a href="https://github.com/thu-sail-lab/Time-RCD/tree/768bb4e2b019280bd47eb116ef976ca1b8360b0f">TimeRCD fast 版本</a>的阈值网格计算。其周期函数接收剔除缺失行后的完整二维矩阵。此处评分范围与 TSB-AD-M 的 180 个完整文件不同。</p></section>'
    ])