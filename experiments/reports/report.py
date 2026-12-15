"""Atomic, portable, offline report. Tables open only on complete evaluation units."""
from base import *
import html,datetime
import case_view,rca_report,paper_report
from collect import targets,candidates,count_best
import exploration_rules as rules
MAIN='TRACE与多分辨率TRACE评测.html'
STUDY='多分辨率TRACE冻结推理实验.html'
NAMES={'trace':'TRACE','mr':'Multi-resolution TRACE'}
METRICS=('VUS-PR','VUS-ROC','AUC-PR','AUC-ROC','Standard-F1','PA-F1','Event-based-F1','R-based-F1','Affiliation-F')
CSS="""
*{box-sizing:border-box}body{margin:0;background:white;color:#162630;font:16px/1.65 "Segoe UI","Microsoft Yahei",sans-serif}main,.bar>div{width:min(1540px,94%);margin:auto}main{padding:2.3rem 0 6rem}
a{color:#145a81;text-underline-offset:4px}a:hover{color:#b12032}.bar{border-bottom:1px solid #becfd2;background:#f4f8f7}.bar>div{display:flex;gap:1.7em;align-items:center;flex-wrap:wrap;font-size:14px;padding:12px 0}.bar a{font-weight:550;text-decoration:none}.bar b{letter-spacing:.07em;color:#155b54;margin-right:auto}
h1,h2,h3{font-family:Georgia,"Noto Serif CJK SC","SimSun",serif;line-height:1.28}h1{font-size:clamp(27px,3vw,45px);margin:0 0 .6em}h2{font-size:clamp(24px,2.2vw,32px);margin:0 0 .8em}h3{font-size:21px}
p{margin:.5rem 0 1rem}.note,.muted{color:#50616b;font-size:14px}.lede{max-width:90ch}.stamp{color:#3b635e;font-size:14px;letter-spacing:.035em;margin-bottom:.8rem}section{border-top:1px solid #baccce;margin:2.4em 0;padding-top:1.7em;scroll-margin:12px}
.box{overflow-x:auto;margin:1.2em 0}.paper{border-collapse:collapse;min-width:680px;width:100%;border-block:2px solid #192529;font-family:Cambria,"Microsoft YaHei",serif;font-size:15px;text-align:right;font-variant-numeric:tabular-nums;line-height:1.45}.paper th,.paper td{padding:.45rem .62rem;white-space:nowrap}.paper thead{border-bottom:1px solid #58656a}.paper .sep{border-top:1px solid #839395}.paper tr>*:first-child{text-align:left}.paper .focus,.win{color:#b11e30;font-weight:bold}.paper .next{color:#174cb2;text-decoration:underline;text-underline-offset:3px}.paper tr:hover{background:#f2f8f8}.paper caption{font-size:16px;text-align:left;margin-bottom:9px}.paper .key{background:#f2f7f6;border-left:1px solid #46565b}
.splits{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;margin:1.6rem 0}.mini{background:#f3f7f6;padding:1rem 1.25rem;border-top:3px solid #43765b}.mini strong{font:600 22px Georgia,"Microsoft YaHei",serif;display:block}.mini small{font-size:14px}.mini progress{width:100%;height:10px;accent-color:#357967;display:block;margin:.65rem 0}.methods{max-width:100ch}.methods code{overflow-wrap:anywhere}summary{cursor:pointer}.methods p{white-space:pre-wrap}.tsbplot{display:block;width:min(980px,100%);margin:1em auto}.hint{padding:.85em 1em;border-left:3px solid #356a86;background:#f4f8fb}
@media(max-width:800px){.splits{grid-template-columns:1fr;gap:.55em}.bar>div{gap:1em}.bar b{width:100%}.paper{font-size:13px}main{padding-top:1.4rem}}
@font-face{font-family:"WB-Latin-TNR";src:local("Times New Roman"),local("TimesNewRomanPSMT"),local("Times");unicode-range:U+0000-00FF,U+0100-024F,U+1E00-1EFF,U+2000-206F,U+20A0-20CF,U+2100-214F,U+2150-218F,U+2190-22FF,U+25A0-25FF,U+FB00-FB4F;}
@font-face{font-family:"WB-Hans-Noto";src:local("Noto Sans SC"),local("Noto Sans SC VF"),local("Noto Sans CJK SC"),local("Source Han Sans SC"),local("Microsoft YaHei");unicode-range:U+2E80-2EFF,U+3000-303F,U+3100-312F,U+31A0-31BF,U+3400-4DBF,U+4E00-9FFF,U+F900-FAFF,U+FE10-FE1F,U+FE30-FE4F,U+FF00-FFEF,U+20000-2FA1F;}
html,body,html body *:not(.katex):not(.katex *){font-family:"WB-Latin-TNR","WB-Hans-Noto","Times New Roman","Noto Sans SC","Microsoft YaHei",sans-serif !important;}
"""
MATH_HEAD="""<link rel="stylesheet" href="mathlib/katex.min.css">
<link rel="stylesheet" href="mathlib/formulas.css">
<script defer src="mathlib/katex.min.js"></script>
<script defer src="mathlib/formulas.js"></script>
"""
def wrap(title,content,study=False):
    nav=[('总览',MAIN),('TSB-AD-M',MAIN+'#tsb'),('TimeRCD 论文协议',MAIN+'#timercd'),('根因定位',MAIN+'#rca'),('逐序列案例',MAIN+'#cases'),('冻结推理实验',STUDY)]
    links=''.join(f'<a href="{url}">{label}</a>' for label,url in nav)
    now=datetime.datetime.now().astimezone().isoformat(timespec='seconds')
    return f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>{title}</title><style>{CSS}</style>{MATH_HEAD if (HERE/"mathlib/katex.min.js").exists() else ""}</head><body><nav class="bar"><div><b>TRACE / MULTIVARIATE</b>{links}</div></nav>
    <main><div class="stamp">16,000 – 24,000 步　·　报告写入时间 {now}</div><h1>{title}</h1>{content}
    <footer class="note">本页由本地回执生成。重新打开或刷新页面可读取最新文件。逐序列资源存放在同目录的 case_assets 中。</footer></main></body></html>'''
def write(name,s):
    import re
    def hyperlink(match):
        dst=script(HERE/match[1])
        return 'href="'+os.path.relpath(dst,HERE).replace(os.sep,'/')+'"'
    s=re.sub(r'href="([a-zA-Z0-9_-]+\.py)"',hyperlink,s)
    target=HERE/name
    tmp=target.with_suffix('.part');tmp.write_text(s,'utf8');tmp.replace(target)
def table(title,keys,rows):
    return '<div class="box"><table class="paper"><caption>'+title+'</caption><thead><tr>'+''.join('<th>'+k+'</th>' for k in keys)+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'
def loaded():
    # Count only fully committed summaries. No cluster metadata is required.
    def suite_progress(suite):
        progress={}
        for model,step in order():
            key=f"{suite}/{model}/{step}"
            file=HERE/key/"summary.json"
            if file.exists():
                n=len(read(file)["files"])
                progress[key]=[n,n]
        return dict(progress=progress,updated="归档快照，仅计完整回执")
    return [suite_progress(key) for key in ("tsb","timercd")]
def summary():
    a,b=loaded();prog={**a.get('progress',{}),**b.get('progress',{})}
    rca=rca_report.records(HERE);rw=rca_report.winners(rca)
    counts=[tuple(sum(v[j] for k,v in prog.items() if k.startswith(suite+'/')) for j in (0,1)) for suite in ('tsb','timercd')]
    total=sum(len(r['rows']) for r in rca)
    def card(title,ready,size,txt):
        return f'<div class="mini"><strong>{title}</strong><progress value="{ready}" max="{size}"></progress>{ready:,} / {size:,} <small>{txt}</small></div>'
    text='<div class="splits">'+card('TSB-AD-M',counts[0][1],3240,'条已评分，已推理 '+str(counts[0][0])+' 条')+card('TimeRCD',counts[1][1],1224,'条已评分，已推理 '+str(counts[1][0])+' 条')+card('根因定位',total,18*41,'个协议面板已完成')+'</div>'
    lines=[]
    for m,name in NAMES.items():
        cells=[]
        for suite,n in [('tsb',180),('timercd',68),('rca',3)]:
            if suite=='rca':
                d=rw.get(m);k=sum(1 for r in rca if r['model']==m and r['selection_mrr'] is not None)
                val=d['selection_mrr'] if d else None
            else:
                arr=candidates(suite,m);k=len(arr);d=arr[0][-1] if k else None;val=arr[0][0] if k else None
            if k:cells.append(f'<td>{d["step"]:,} 步　<b>{100*val:.4f}%</b><br><span class="note">{"最佳" if k==9 else "暂列首位"} · {k}/9</span></td>')
            else:cells.append('<td class="muted">等待首份完整成绩</td>')
        lines.append('<tr><td>'+name+'</td>'+''.join(cells)+'</tr>')
    text+=table('表 1　各架构在三个评价口径下的领先权重',['架构','TSB-AD-M · VUS-PR ↑','TimeRCD · VUS-PR ↑','根因定位 · MRR ↑'],lines)
    text+='<p class="note">TSB-AD-M 以 180 条完整序列等权，TimeRCD 在 68 条评分后缀上先算来源均值，再等权平均 5 个来源。根因定位以 MSDS 直接服务、SWaT 与 WADI.A2 的 MRR 等权。只在完成同一口径的全部 9 份权重后标为最佳，同分取较早一步。按测试表现回顾的最高值含选模偏差，不能视作独立泛化估计。</p>'
    text+='<details><summary>逐权重进度与回执时间</summary><p class="note">TSB-AD-M 最近同步 '+a.get('updated','等待')+'　·　TimeRCD / RCA 最近同步 '+b.get('updated','等待')+'</p>'
    detail=[]
    for m,s in order():
        data=[prog.get(f'{k}/{m}/{s}',[0,0]) for k in ('tsb','timercd')]
        n=next((len(r['rows']) for r in rca if r['model']==m and r['step']==s),0)
        detail.append(f'<tr><td>{NAMES[m]} · {s:,}</td>'+''.join(f'<td>{p} / {q}</td>' for p,q in data)+f'<td>{n} / 41</td></tr>')
    return text+table('完成数量',['权重','TSB-AD-M 推理 / 评分','论文协议推理 / 评分','根因面板'],detail)+'</details>'
def plot(series):
    vals=[y for row in series.values() for x,y in row]
    if len(vals)<2:return ''
    low=min(vals)-.5; high=max(vals)+.5
    def point(step,y):return (75+(step-16000)*.09375,222-175*(y-low)/(high-low))
    out='<svg class="tsbplot" viewBox="0 0 900 266" role="img" aria-label="VUS-PR 随训练步数的变化"><text x="8" y="20">VUS-PR ↑ (%)</text>'
    for value in np.linspace(low,high,5):
        x,y=point(16000,value)
        out+=f'<path d="M74 {y}H840" stroke="#d8dfdf"/><text x="66" y="{y+5}" text-anchor="end">{value:.2f}</text>'
    for k in range(16,25):
        x,_=point(k*1000,0);out+=f'<text x="{x}" y="248" text-anchor="middle">{k}k</text>'
    for i,(m,c) in enumerate([('mr','#43765b'),('trace','#23648c')]):
        out+=f'<text x="{480+i*250}" y="20" fill="{c}">● {NAMES[m]}</text>'
        prev=None
        for s,v in sorted(series[m]):
            x,y=point(s,v)
            if prev and prev[0]+1000==s:out+=f'<path d="M{prev[1]} {prev[2]}L{x} {y}" stroke="{c}" stroke-width="2"/>'
            out+=f'<circle cx="{x}" cy="{y}" r="4" fill="{c}"><title>{NAMES[m]} · {s} · {v:.4f}</title></circle>'
            prev=s,x,y
    return out+'</svg>'
def tsb():
    out='<section id="tsb"><h2>TSB-AD-M 官方协议</h2><p>每条序列从第一个有效点开始。六个外部倍率 1、2、4、8、16、32，窗长 2,048、步长 512。窗内稳健归一化，重叠窗的 logit 取均值，按真实块中心插回原时间轴后分别取 Softplus，再等权平均。</p>'
    rows=[];series={m:[] for m in ARCH}
    for m in ('mr','trace'):
        data={r['step']:r['metrics'] for _,_,r in candidates('tsb',m)}
        for s in range(16000,25000,1000):
            line='<tr'+(' class="sep"' if s==16000 else '')+'><td>'+NAMES[m]+f'</td><td>{s:,}</td>'
            if s in data:
                series[m].append((s,data[s]['VUS-PR']*100))
                for k in METRICS:
                    v=data[s][k];values=sorted({q[k] for q in data.values()},reverse=True)
                    rank=values.index(v);cls=('focus' if rank==0 else 'next' if rank==1 else '') if len(values)>1 else ''
                    line+=f'<td class="{cls}">{v*100:.4f}</td>'
            else:line+='<td class="muted" colspan="9" style="text-align:center">待完整评分</td>'
            rows.append(line+'</tr>')
    return out+plot(series)+table('表 2　多变量 180 文件宏平均（%）',['模型','Step']+[k+' ↑' for k in METRICS],rows)+'<p class="note">同一架构内最高值标红，次高值加蓝色下划线。九项均越高越好。先按有效特征行筛选，再用第一通道原精度计算周期，使用固定版本 303dffb 的官方评价函数及等价向量化加速。只统计 Eva，开发集不计入。</p></section>'
def main():
    b=targets()
    content='<p class="lede">两种架构分别比较 16k 至 24k 的九份权重。每隔 1,000 步取一份，允许三个任务口径各自选出不同的权重。</p>'
    content+=summary()+tsb()+paper_report.render(HERE)+rca_report.render(HERE)
    content+='<p class="note">案例使用各自异常检测协议的领先权重。每份权重完成全量评分后同步分数，曲线就绪 '+str(count_best())+' / 496。未同步的曲线保持空白。</p>'
    if (case_view.OUT/'reference.json').is_file() or case_view.REF.is_dir():
        content+=case_view.render(b)
    else:
        content+='<p id="cases">公开归档不含逐点曲线。重建案例需另行准备参考序列与逐点分数。</p>' 
    write(MAIN,wrap('TRACE 与 Multi-resolution TRACE 评测',content))
    study()
def study():
    import page50
    write(STUDY,wrap('Multi-resolution TRACE 冻结推理实验',page50.render(),True))
if __name__=='__main__':main()
