"""RCA section of the offline sweep report."""
import json
from pathlib import Path
from rca_protocol import ARCH, NAMES, FIELDS, PANELS, SELECT, STEPS, select, winners

CORE = {'msds-direct-service-logs':'MSDS · 直接注入服务','swat-thuml':'SWaT · 直接目标通道',
        'wadi-a2':'WADI.A2 · 直接目标通道','msds':'MSDS · 指标代理'}
ORDER=[('core',p) for p in CORE]+[(s,p) for k in ("SLRCA","SPARCE","AERCA") for s,p in PANELS if s==k]

def records(root):
    rows=[]
    for m in ARCH:
        for step in STEPS:
            f=Path(root)/'rca'/m/str(step)/'summary.json'
            if not f.is_file():
                continue
            r=json.loads(f.read_bytes())
            if (m,step,ARCH[m]) != (r["model"],r["step"],r["architecture"]):
                raise ValueError("Checkpoint identity mismatch "+str(f))
            if select(r["rows"]) != r["selection_mrr"] or r["complete"] != (len(r["rows"])==len(PANELS)):
                raise ValueError("Invalid RCA receipt "+str(f))
            rows.append(r)
    return rows

def label(s,p):
    return CORE[p] if s=="core" else f"{s} · {p.replace('lotka_volterra','Lotka–Volterra').replace('lorenz96','Lorenz96')}"

def render(root):
    runs=records(root)
    top=winners(runs)
    by_key={(r['model'],r['step']):r for r in runs}
    index={p:i for i,p in enumerate(ORDER)}
    compact=[]
    for m in ARCH:
        for step in STEPS:
            r=by_key.get((m,step),{})
            vals={index[x["suite"],x["panel"]]:[x["metrics"][k] for k in FIELDS[x['suite']]] for x in r.get('rows',[])}
            compact.append([m,step,vals])
    groups=[[s,label(s,p),PANELS[s,p][0]] for s,p in ORDER]
    blob=json.dumps([groups,FIELDS,NAMES,compact],ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    bar=[]
    total=sum(len(r["rows"]) for r in runs)
    ready=sum(r["selection_mrr"] is not None for r in runs)
    def cell(x,cls=''):
        if x is None:
            return '<td class="rmiss">—</td>'
        return f'<td class="{cls}" title="{x:.10f}">{100*x:.4f}</td>'
    for m in ARCH:
        count=sum(r['model']==m and r['selection_mrr'] is not None for r in runs)
        t=top.get(m)
        if t:
            text=('最佳' if count==9 else '暂列首位')+f"为 {t['step']:,} 步，宏平均 MRR {t['selection_mrr']*100:.4f}"
        else:
            text='等待三个直接目标面板'
        bar.append(f'<li><strong>{NAMES[m]}</strong>　{text}（{count}/9）</li>')
    lines=[]
    for step in STEPS:
        cols=[f'<th scope="row">{step:,}</th>']
        for m in ARCH:
            r=by_key.get((m,step),{})
            vals={v['panel']:v['metrics']['MRR'] for v in r.get('rows',[]) if v['suite']=='core'}
            cols.extend(cell(vals.get(p),'rleft' if i==0 else '') for i,p in enumerate(SELECT))
            best=m in top and top[m]['step']==step
            cols.append(cell(r.get('selection_mrr'),'rbest' if best else 'rmean'))
        lines.append('<tr>'+''.join(cols)+'</tr>')
    options=''.join(f'<option value="{i}">{k} · {n0} 起</option>' for i,(_,k,n0) in enumerate(groups))
    return CSS + f'''
<section id="rca" class="rcabranch">
<h2>根因定位</h2>
<p>直接目标排名已汇总 {ready}/18 份权重，全部协议已汇总 {total}/738 个面板结果。所有指标均乘 100，越高越好。</p>
<ul>{"".join(bar)}</ul>
<h3>按直接目标的宏平均 MRR 选择权重</h3>
<p>每起事件取首个正确根因排名的倒数，先在数据集内平均，再给三个直接目标数据集各 1/3 权重。MSDS 的服务排名由服务成员的最大分数产生。指标代理和扩展协议单独报告。各模型独立比较 9 个检查点，采用未舍入值，相同分数取较早步数。此处展示回顾性最优结果。</p>
<div class="rscroll"><table class="rgrid"><thead>
<tr><th rowspan="2">Step</th><th class="rleft" colspan="4">TRACE · MRR ↑</th><th class="rleft" colspan="4">Multi-resolution TRACE · MRR ↑</th></tr>
<tr>{'<th class="rleft">MSDS</th><th>SWaT</th><th>WADI.A2</th><th>宏平均</th>'*2}</tr></thead>
<tbody>{''.join(lines)}</tbody></table></div>
<p class="rlow">MSDS 直接注入服务 29 起，SWaT 直接目标 35 起，WADI.A2 直接目标 11 起。<span class="rwarning">红色粗体</span>表示当前可用权重中各自选出的最高宏平均。横线表示暂无有效测值。</p>
<h3>各协议的详细指标</h3>
<div class="rfilter"><label for="trca-panel">评测面板</label><select id="trca-panel">{options}</select>
<button type="button" id="trca-prev">上一组</button><button type="button" id="trca-next">下一组</button>
<span class="rlow" id="trca-count" aria-live="polite"></span></div>
<p class="rlow" id="trca-note"></p><div class="rscroll"><table class="rgrid" id="trca-table"></table></div>
<p class="rlow">明细表以红色粗体标出同一模型在所选面板的逐指标最高值，允许并列。各列最优可能来自不同权重，主排名只依据三个直接目标面板的宏平均 MRR。</p>
<details><summary>评测窗口、引用范围与可比性</summary>
<p>两种架构均严格载入联合训练快照。Multi-resolution TRACE 在每个输入窗内运行 1、8、32 倍分支。根因定位沿用各面板登记的输入窗口，不套用异常检测的外部六尺度打分。</p>
<p>核心协议均已知事件区间。窗口最大 512 点，步长 128，含末端锚定窗，短事件只产生一窗。以登记正常段或事件前最多 512 行进行稳健归一化，各通道取有效窗内最大根因概率。分别展示 MSDS 的直接服务与 577 起指标代理事件。</p>
<p>SLRCA 有 13 个面板，四类合成数据各三个种子，另有固定 MSDS 面板。SPARCE 的 50 点窗取自冻结清单，按外部评分接口计分，未使用其检测器筛选。AERCA 有 22 个面板，AC* 依作者代码在本面板全部端点的预热后分数上估计 POT 阈值。该项属于转导式评测，未参与主排名。</p>
</details>
<script type="application/json" id="trca-data">{blob}</script>
''' + JS + '</section>'

CSS=r'''
<style>
.rcabranch{margin:36px 0;line-height:1.62;color:#162b39;scroll-margin-top:52px}
.rcabranch .rscroll{overflow-x:auto;margin:12px 0 18px}
.rcabranch .rgrid{border-collapse:collapse;font:15px/1.45 Georgia,'Times New Roman','Songti SC',serif;font-variant-numeric:tabular-nums;border-top:2px solid #152534;border-bottom:2px solid #152534;width:100%;margin:0}
.rcabranch .rgrid td,.rcabranch .rgrid th{padding:5px 9px;border:0;background:transparent;text-align:right;white-space:nowrap;color:#162b39}
.rcabranch .rgrid thead{border-bottom:1px solid #152534}
.rcabranch .rgrid thead th{font-weight:600}
.rcabranch .rgrid th[colspan]{text-align:center;border-bottom:1px solid #809099}
.rcabranch .rgrid tbody th:first-child,.rcabranch .rgrid thead th:first-child{text-align:left}
.rcabranch .rgrid td.rmean{font-weight:600}
.rcabranch .rgrid td.rbest{font-weight:700;color:#ab252f}
.rcabranch .rgrid td.rmiss{color:#8e999e}
.rcabranch .rgrid .rleft{border-left:1px solid #9fa9ae}
.rcabranch .rgrid tr.rnext>*{border-top:1px solid #152534}
.rcabranch .rgrid tbody tr:hover{background:#f2f5f5}
.rcabranch .rfilter{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:14px 0}
.rcabranch .rfilter select{width:auto;max-width:100%;border:1px solid #aabac5;padding:7px;background:#fff;color:#142733}
.rcabranch .rfilter button{padding:7px 14px;background:#fff;color:#154667;border:1px solid #abbcc7;cursor:pointer}
.rcabranch .rlow{color:#4e6576;font-size:14px}
.rcabranch .rwarning{color:#ab252f;font-weight:700}
.rcabranch h3{margin-top:1.2em}
</style>
'''
JS=r'''
<script>
(()=>{
const get=id=>document.getElementById('trca-'+id);
const [groups,fields,names,records]=JSON.parse(get('data').textContent);
const panel=get('panel');
const info={
core:'事件内按候选排名，Hit@1 只要求首位命中任一真根因。Recall 以全部真根因计数，AC 以可命中的真根因数为分母。右侧列可横向滚动查看。',
SLRCA:'按事件短窗逐前缀取最大根因 logit。合成数据使用 17 点历史，MSDS 使用 14 点。各随机种子的测试事件分别计分。',
SPARCE:'以原记录第 0 行为窗口网格原点，按冻结标注计算。CW-RCS 按窗口汇总，其余按事件汇总。SMD 的 28 条记录注册 327 起事件，325 起可评价。',
AERCA:'逐端点计算长度 2K+1 的尾窗。线性、Lorenz96、Lotka–Volterra 为 3 点，非线性为 11 点，两个 MSDS 面板分别为 3 和 15 点。整段列按事件根因并集，AC* 列为转导式 POT。'
};
function render(){
 const id=+panel.value,[suite,label]=groups[id],keys=fields[suite];
 get('note').textContent=info[suite];
 const n=records.filter(r=>r[2][id]).length;
 get('count').textContent=n+'/'+records.length+' 份权重';
 let html='<thead><tr><th>模型</th><th>Step</th>'+keys.map(k=>'<th>'+k+' ↑</th>').join('')+'</tr></thead><tbody>';
 for(const [m,title] of Object.entries(names)){
   const part=records.filter(r=>r[0]===m);
   const best=keys.map((_,k)=>Math.max(...part.map(r=>r[2][id]?.[k]??-Infinity)));
   part.forEach(([,step,vals],i)=>{
     const y=vals[id];
     html+='<tr class="'+(i===0?'rnext':'')+'">'+(i===0?'<th rowspan="'+part.length+'" scope="rowgroup">'+title+'</th>':'')+'<td>'+step.toLocaleString('en-US')+'</td>';
     html+=keys.map((_,k)=>y?.[k]==null?'<td class="rmiss">—</td>':'<td class="'+(n>1&&y[k]===best[k]?'rbest':'')+'" title="'+y[k].toFixed(10)+'">'+(y[k]*100).toFixed(4)+'</td>').join('')+'</tr>';
   });
 }
 const el=get('table');el.setAttribute('aria-label',label);el.innerHTML=html+'</tbody>';
 get('prev').disabled=id===0;
 get('next').disabled=id===groups.length-1;
}
panel.onchange=render;
for(const [button,delta] of [['prev',-1],['next',1]])get(button).onclick=()=>{panel.value=+panel.value+delta;render()};
render();
})();
</script>
'''
