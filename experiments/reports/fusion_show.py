"""Generate a reproducible no-network report from verified complete cohorts."""
from html import escape as e
import balance_public,fusion_grid_html,fusion_math,branch_normalize as bn,fusion_pair as fp
from fusion_summary import *
def pct(v,d=4):
    return ('%.*f'%(d,100*v)) if v is not None else '—'
def change(v,d=3):return ('%+.*f'%(d,100*v))
def details(t,s):return '<details><summary>'+t+'</summary>'+s+'</details>'
def find(s,*k):return s['results'].get('|'.join(k))
def card(title,v,foot):return f'<div class="mini"><small>{title}</small><strong>{v}</strong>{foot}</div>'
def rule(key):
    m,i,j=key
    if m=='cross':
        k,b=j.split('/')
        return f'原序列内层取{I[i]}，六个外部倍率按{EST[k]}合并，差分路径保留双均值。两路时间中秩按{BLEND[b]}融合。详见稳健外层公式。'
    if m=='balance':return EST[i]+' / 差分均值 · '+BLEND[j]+'。以稳健六尺度输出作为原路 A，保留差分路 B 的 Softplus 均值。分别取两路的时间中秩，按本节的权重合并，公式与全部变体见下方稳健融合。'
    if m.startswith('early'):
        return M[m]+'。在每个外部倍率内分别取原序列与差分 Softplus 分数的时间秩，先执行两路运算，再按 '+O[j]+' 合并这六条曲线。'+fp.describe(i)
    if m in ('both4','mix4','delta4'):
        return M[m]+f'。变化路径内层用{I[i]}，外层用{O[j]}。其余路径均保留双均值。'+fp.describe('l4')
    if m=='joint':
        a,b=i.split('/')
        return f'两路内部均使用三个头的 Softplus 均值。原路外层取{O[a]}，差分路外层取{O[b]}。'+fp.describe(j)
    if m=='pair':return f'两路内部均使用三个头的 Softplus 均值。原路外层取{O[i]}，差分路外层取均值。'+fp.describe(j)
    if m in ('cal','calmix'):return bn.describe(i)+f' 外层取{O[j]}。'+('再与未修改的差分分数取时间中秩均方根。' if m=='calmix' else '')
    return f'修改范围为{M[m]}。修改的分支内部取{I[i]}，外部取{O[j]}。'+('仅使用原序列。' if m=='raw' else '其余分支保留双均值，两路按时间中秩均方根融合。')
def intro(s,table):
    b=s['winner'];prev=find(s,'mix','mean','mean');base=find(s,'raw','mean','mean')
    r=s['chosen_eval'];sel=s['selection']
    ds=pct(r['mean'])+'%' if r else '待全量评估'
    state='全部完成' if s['done'] else '测评进行中'
    msg=f'距 50% 还差 {pct(.5-b["mean"])} 个百分点。' if b['mean']<=.5 else '该组合在已查看的 180 条上超过 50%，仍需新数据独立验证。'
    txt=f"""<style>#f51 .mini,#f51 code,.f51-links a,#f51-details code{{overflow-wrap:anywhere;min-width:0}}#f51 .mini strong{{font-size:29px}}.f51-links{{display:flex;gap:.4rem 1.3rem;flex-wrap:wrap}}#f51 .paper td:first-child{{min-width:11em;max-width:34em;white-space:normal}}#f51 tbody tr:first-child{{background:#eef6f3}}#f51 a{{text-underline-offset:3px}}#f51 details,#f51-details details{{margin:.6em 0}}#f51 sup{{color:#27765c}}#f51 .box,#f51-details .box{{max-height:65vh}}#f51 .paper thead th,#f51-details .paper thead th{{position:sticky;top:0;z-index:1;background:#f1f6f5}}#f51 .mini progress{{margin-bottom:.1em}}</style>
<section id="f51"><div class="f51-links"><a href="#f51-results">最佳融合与对照</a><a href="#robust51">两种超过 50% 的方案</a><a href="#balance-events">案例漏报对照</a><a href="#f51-heads">三个检测头</a><a href="#fusion-grid">内外组合热图</a><a href="#persistence">全来源持续异常</a><a href="#f51-details">复现与搜索</a><a href="#fusion-math">推导与梯度</a><a href="#history">历次对照</a></div>
<h2>两次取均值，掩盖了多少异常信号？</h2>
<p>MR-TRACE 22k 冻结推理　·　TSB-AD-M 的 180 条多变量序列　·　{state}　·　数据截至 {s['stamp']}</p>
<div class="splits">"""+card('原始六尺度 · VUS-PR ↑',pct(base['mean'])+'%','内部 3 个检测头，外部 6 个倍率，均取算术均值。')+card('开发集选择 · VUS-PR ↑',ds,description(sel['key']))+card('已完成组合的回顾最高值 · VUS-PR ↑',pct(b['mean'])+'%',description(b['key']))+'</div>'
    txt+=f"""<p class="lede"><b>{description(b['key'])}</b> 在全部 180 条上达到 <b>{pct(b['mean'])}%</b>，较原始 MR 提升 {pct(b['mean']-base['mean'])} 个百分点，较上一轮原序列与差分时间秩均方根的 {pct(prev['mean'])}% 提升 {pct(b['mean']-prev['mean'])} 个百分点。{msg}</p>
<p>该组合较上一轮改善 {sum(1 for _,_,_,x,y in s['by_file'] if y>x+1.e-10)} 条，下降 {sum(1 for _,_,_,x,y in s['by_file'] if y<x-1.e-10)} 条。Exathlon 为 {pct(b['ex'],2)}%，其余 155 条为 {pct(b['rest'],2)}%。<b>回顾最高值用于定位问题，不能作为盲测或已证实的泛化增益。</b> 所有文件都用同一规则，没有按序列选择模型。</p>
<p class="hint">所有候选沿用同一份 22k 权重。开发排序只读 12 条与测试观测矩阵不重复的序列，覆盖 7 个来源。对每个候选，计算相对上一轮双路基准的逐文件平均提升、各来源等权平均提升，取二者较小值最大者。并列依次比较逐一排除来源后的最差提升、文件均值和来源均值。当前候选在开发集的两项增益为 {change(sel['criteria'][2])} 和 {change(sel['criteria'][3])} 个百分点。随新组收齐开发结果，选择会更新。既有权重和研究方向已参考过公开测试结果，12 条开发序列也经过多轮复用。<a href="#robust51">查看稳健融合的两个案例</a>。其中 50.1884% 的方案相比 49.1004% 的增益几乎都来自 MSL 和 SMAP。</p>
<h3>已完成 {s['finished']:,} / {s['total']:,} 个组合位置</h3>
<p>每组必须收齐 180 条才进入整体排名。组合数含跨组重复对照与数值等价规则。下面每个进度条只统计已通过该组评分校验的文件。</p><div class="splits">"""
    for stage in V:
        n=s['sizes'][stage]
        txt+=card(V[stage]+f' · {len(specs(stage)):,} 个组合',f'{n} / 180',f'<progress max="180" value="{n}"></progress>开发 {s["progress"]["sizes"].get(stage,{}).get("dev",0)} / 12')
    txt+='</div>'
    f=[k for k,v in s['progress']['jobs'].items() if v]
    if f:txt+='<p class="hint">以下作业退出异常，未完成的结果不参与排名。'+e('、'.join(f))+'</p>'
    txt+=f"""<p>原序列和差分各使用同样的六个外部倍率。两路独立外融合组固定内部均值，分别在每条路径尝试 16 种六尺度合并，再比较 13 种路径间合并，共 16 × 16 × 13 个组合。四张主热图则固定两路间的均方根，检验内部 14 种与外部 16 种运算。分支校准另测 10 × 3 × 2 个组合。再用 828 个组合比较先融合两路与最后用四次幂均值融合的差别。另有 288 个组合对比稳健外融合、相对比重和幂次。最后将 14 种内部读出与 12 种稳健外融合、4 种两路运算交叉，补充 672 个对照。</p>
<h3 id="f51-results">哪些变化提高了排序，哪些改善了持续识别</h3>"""
    def line(r,title):
        a=r['diag']
        return [title,pct(r['mean']),change(r['mean']-base['mean']),pct(r['ex'],2),pct(r['rest'],2),pct(r['unique'],2)]+([pct(a[i],2) for i in (0,3,4)]+[str(int(a[5]))] if a else ['—']*4)
    rows=[];seen=set()
    def push(r):
        if r and tuple(r['key']) not in seen:
            rows.append(line(r,description(r['key'])));seen.add(tuple(r['key']))
    for row in [b,base,prev,r]:push(row)
    for k in [('raw','max','mean'),('raw','fine','mean'),('raw','mid','mean'),('raw','slow','mean'),('raw','mean','max'),('raw','max','max'),('raw','mean','prob'),('mix','mean','trim'),('pair','trim','l4'),('mix','max','mean'),('delta','max','mean'),('both','max','mean')]:push(find(s,*k))
    for row in [find(s,'balance','ptrim','level8'),find(s,'balance','trim','contrast4')]:push(row)
    for row in sorted(s['best'].values(),key=lambda r:-r['mean']):push(row)
    txt+=table('主结果及必要的机制对照。VUS-PR 和覆盖率均为百分数，差值为百分点。',['统一规则','VUS-PR ↑','较 MR ↑','Exathlon ↑','去除 Exathlon ↑','去重 164 ↑','中段 1% ↑','中段 5% ↑','短事件 5% ↑','中段空 5% ↓'],rows)
    txt+="""<p>中段指长度至少 512 点的 287 起事件的中间三分之一，共 133,717 点。短事件共 432,109 个异常点。覆盖率按点数加权。中段空指事件内至少有一次命中却完全漏掉中段。只在诊断时用每份文件的正常标签固定 1% 或 5% 误报预算，预算向下取整，阈值并列用同文件固定随机排列打破。VUS-PR 计算不使用该阈值。独立外融合大网格在全量评分后补算该组最高组合的诊断，未计算的诊断标为横线。</p>"""
    if find(s,'pair','trim','l4'):
        txt+='<p>固定差分的外部均值时，原路截尾与两路四次幂均值取得 49.6916%。相比先前 49.1004%，长事件中段在 5% 预算下从 59.61% 降至 58.76%，短事件覆盖从 40.49% 升至 41.14%。VUS-PR 上升不保证持续识别同步变好。</p>'
    if find(s,'pair','trim','l4'):
        txt+='<p>相对 49.1004% 的旧双路方案，截尾与四次幂均值从 MSL、SMAP 分别获得全体平均分的 +0.305、+0.270 个百分点。Exathlon 从 95.99% 小幅回落到 95.89%。对比双均值与直接最大值时，单看发生过高分的事件会忽略正常时段同时升高的尖峰。</p>'
        def fmtcol(v,x):
            return f'<b class="win">{pct(v)}</b>' if v==max(x) else pct(v)
        mat=[[find(s,'pair',k,j)['mean'] for j in P] for k in O]
        allv=sum(mat,[])
        rows=[[O[k],pct(find(s,'raw','mean',k)['mean'])]+[fmtcol(v,allv) for v in line] for k,line in zip(O,mat)]
        txt+=details('展开 16 种外层规则与 13 种两路合并的完整对照',table('内层均值固定。第二列只用原序列，其余列额外使用外层取均值的差分。单位为 VUS-PR ↑（%）。',['原路外融合','原路单用 ↑']+[j+' ↑'for j in P.values()],rows))
    if s.get('sizes',{}).get('balance')==180:
        txt+='<p>为区分排序与持续识别，请对照<a href="#balance-events">五个案例的分段命中图</a>。概率截尾 L8 相对上轮双路 RMS，在 1% 预算下，Exathlon 182、199 的中段覆盖分别下降 15.72、23.39 个百分点，193 却提升 37.58 个百分点。SWaT 172 在 5% 预算下仍有连续超过 31,000 点的异常未被两条新规则各自识别。</p>'
    txt+=details('复现当前最高组合的完整步骤',f'<p>{rule(b["key"])}</p><p>固定规则键 <code>{e(str(list(b["key"])))}</code>，全体文件共用。调用 <a href="replay_readout.py">replay_readout.infer</a> 输入模型读取器、无标签观测矩阵和上述规则键，返回完整时间轴的分数。</p><p>各符号及算子见<a href="#fusion-math">内外两层公式</a>，原始窗口与差分窗口的构造见<a href="#f51-details">复现说明</a>。</p>')
    by=sorted(s['by_source'].items(),key=lambda p:-p[1][4])
    txt+=details('对比 17 个来源，查看相对上一轮双路基准的增益来自哪里',table('统一使用全体文件最高组合，不在各来源重新选择。',['来源','文件','原 MR ↑','上一轮 ↑','当前组合 ↑','来源差 ↑','对总分贡献 ↑'],[[a,x[0],*[pct(q,2) for q in x[1:4]],change(x[3]-x[2]),change(x[4],4)] for a,x in by]))
    txt+=details('查看全部 180 条的改善与退化',table('按当前组合相对上一轮的 VUS-PR 增益降序排列。',['文件','来源','原 MR ↑','上一轮 ↑','当前组合 ↑','变化 ↑'],[[e(f),src,pct(x,2),pct(y,2),pct(z,2),change(z-y)]for f,src,x,y,z in sorted(s['by_file'],key=lambda q:q[3]-q[4])]))
    return txt

def heads(s,table):
    a=s.get('branches')
    txt='<h3 id="f51-heads">内部三个尺度是否真的在共同打分</h3>'
    if a:
        n=s['sizes']['extra']
        rows=[[label,f'{a["means"][k]:.4f}',f'{a["mass"][k]:,.3f}',pct(a['share'][k],7),f'{a["winners"][k]:,}']for k,label in enumerate(('1×','8×','32×'))]
        txt+=f"""<p>已核对 {n} / 180 条原序列，涵盖 {a['n']:,} 组同位置的三路输出。1× 占 Softplus 总量的 <b>{pct(a['share'][0],6)}%</b>。粗分支严格超过细分支的次数为 <b>{a['above']:,}</b>。这批统计按六个倍率中每个有效窗口位置累加，重叠区重复计数，不能当作不重复的样本量。</p>"""
        txt+=table('MR 22k 原序列视图。三路在同一窗内插值至相同时间坐标，取最大值时同分按列顺序计入。',['内部读出','平均 logit','Softplus 总量','占比 (%)','最大值次数'],rows)
        txt+='<p>若粗分支的值始终极小，内部最大值就等同于仅读 1×，内部均值近似把它乘以三分之一。对最终分数统一乘三不会改变排名。实际推理还要经过逆 Softplus、重叠窗平均和时间插值，读出阶段改成最大值可能略微改变排序。外层六个倍率读取的原始时间跨度不同，直接取最大值也可能放大孤立的误报。<b>这一证据只涉及三个末端检测头，无法据此判断粗尺度经过 ATF 传给细尺度的特征没有作用。</b></p>'
    if s.get('contrast'):
        rows=[[r['file'][:3]+' · '+r['file'].split('_')[1],*[pct(r[k],3) for k in ('mean','mx','fine','short','slow','mm')],change(r['mx']-r['mean'])]for r in s['contrast']]
        txt+=table('同一条原序列更换内部读出。前三列及两个粗头均固定外层均值。示例以追踪前期案例为目的，不用于推断整体收益。',['编号 · 来源','原均值 ↑','内最大 ↑','1× 单头 ↑','8× 单头 ↑','32× 单头 ↑','内外皆最大 ↑','内最大增益 ↑'],rows)
    if s.get('per_source'):
        src=s['per_source']
        lines=[]
        for name in sorted(src,key=lambda k:(k!='Exathlon',k)):
            a=src[name];v=a.get('scores')
            cells=[name,f"{a['n']}/{a['total']}"]
            if v:
                cells+=[pct(v[0],2),pct(v[1],2),change(v[1]-v[0]),str(a['plus'])+' / '+str(a['minus'])]+[pct(z,2)for z in v[2:]]
            else:cells+=['—']*9
            lines.append(cells)
        txt+=details('逐来源比较内最大、外最大和三个单头',table('只在该来源的全部文件齐备后计算组内 VUS-PR (%)。升降条数相对原双均值，前三个单头的外层使用均值。',['来源','进度','双均值 ↑','内最大 ↑','差 ↑','升 / 降','只读 1× ↑','只读 8× ↑','只读 32× ↑','仅外最大 ↑','双最大 ↑'],lines))
        if v:=src['Exathlon'].get('scores'):
            txt+=f'<p>Exathlon 25 条已收齐。原路外层取均值时，内部由均值换成最大值，VUS-PR 从 {pct(v[0],2)}% 变为 {pct(v[1],2)}%，变化 {change(v[1]-v[0])} 个百分点。单用内部 1× 读出得到 {pct(v[2],2)}%，内外都取最大值为 {pct(v[6],2)}%。</p>'
    row=find(s,'raw','max','mean')
    if row:
        txt+=f"""<p class="hint">全量内最大、外平均得到 <b>{pct(row['mean'])}%</b>，比双均值 {change(row['gain'],4)} 个百分点，提升 {row['win']} 条，退化 {row['loss']} 条。只读 1× 为 {pct(find(s,'raw','fine','mean')['mean'])}%。</p>"""
    if row and s['sizes']['cross']==180:
        txt+='<p><b>替换内部均值没有带来整体改善。</b> 8× 和 32× 单独读出的全量 VUS-PR 分别为 11.1436% 和 14.6867%。对比 14 种内层读出与 16 种外层规则，单用原序列的最高组合是内层对数均指数、外层等强度，达到 48.0302%。在相同的双路概率截尾 L8 外层下，只把内部均值改成最大值会从 50.1884% 降至 49.8024%。自适应截尾 L4 也从 50.0429% 降至 49.9744%。</p><p>在全部原路窗口，粗头都小于或等于细头。保留内部均值时，单窗的 Softplus 分数近似为细头的三分之一。把这个分数换回概率的运算是 1−exp(−S)。直接用最大值相当于把 S 放大约三倍，再做这种非线性变换。概率较早接近 1，高峰和普通异常之间的差距会被压缩。后续融合会受到影响，即使单条曲线的排序几乎相同。这个现象解释了两种操作无法简单互换，实际优劣以配对测试为准。</p>'
    if (D/'orig_probe.json').exists():
        z=read(D/'orig_probe.json');m=z['22']
        rows=[[str(k)+'k',*[f'{v:.4f}' for v in z[str(k)]['means']],*[pct(t,7) for t in z[str(k)]['share']]]for k in sorted(map(int,z))]
        txt+=f"""<p>在原始训练 checkpoint 上，1k 的 1× 贡献已达 {pct(z["1"]["share"][0],5)}%，22k 达 {pct(m["share"][0],6)}%。22k 检测导出保留的 {m["checked_tensors"]} 个张量逐项一致，含 {m["coarse_tensors"]} 个粗头张量。固定窗口上 BF16 两套权重三路逐点结果完全相同。原始权重改用 FP32，1× 贡献为 {pct(m['fp32']['share'][0],6)}%。低响应在导出前已出现。</p>"""
        txt+=details('展开 10 个原始 checkpoint 的固定探针结果',table('开发序列 023、040、120 各取首、中、末窗，另加白噪声、持续偏移与单点脉冲各一窗，共 12 × 2,048 点。每次输入相同。',['步数','1× logit','8× logit','32× logit','1× 占比 (%)','8× 占比 (%)','32× 占比 (%)'],rows)+'<p>固定探针不代表整个训练集或测试集，无法推断首次发生的精确训练步数。只有 22k 对比了权重导出及两种精度。</p>')
    return txt+'</section>'
def ranktable(s,table):
    txt='<section id="f51-details"><h2>搜索范围与复现</h2>'
    rows=[]
    for stage,ms in GR.items():
        for m in ms:
            k=stage+'-'+m;best=s['best'].get(k);dv=s['dev'].get(k)
            test=s['results'].get('|'.join(dv['key'])) if dv else None
            rows.append([V[stage]+' · '+M[m],description(best['key']) if best else '待齐',pct(best['mean'])if best else '—',description(dv['key']) if dv else '待齐',pct(dv['dev'])if dv else '—',pct(test['mean']) if test else '—'])
    txt+=table('各组独立比较。组内开发候选分别相对原 MR 或上一轮两路均方根评估。第一屏的跨组开发选择统一使用上一轮两路均方根作参照。',['范围','回顾最高组合','测试 ↑','组内开发候选','开发 ↑','候选测试 ↑'],rows)
    ranked=sorted(s['results'].values(),key=lambda r:-r['mean'])
    steps=[];seen=set()
    for r in ranked:
        tag=tuple(r['key']);m,i,j=tag
        if m=='pair':tag=('joint',i+'/mean',j)
        if m=='mix':tag=('joint',j+'/mean','rms') if i=='mean' else tag
        if m=='delta' and i=='mean':tag=('joint','mean/'+j,'rms')
        if m=='both' and i=='mean':tag=('joint',j+'/'+j,'rms')
        if tag in seen:continue
        seen.add(tag)
        steps.append([len(steps)+1,description(r['key']),pct(r['mean']),pct(r['ex']),pct(r['rest']),pct(r['unique'])])
        if len(steps)>=25:break
    txt+=details('按 VUS-PR 排序的前 25 组',table('去掉部分直接重复的对照，其他等价规则可能并列。完整数值可下载。',['名次序号','组合','全量 ↑','Exathlon ↑','其他来源 ↑','去重 ↑'],steps))
    txt+="""<p>结果按 180 份文件等权平均，VUS-PR 越大越好。去重得分按输入和标签逐点相同的 164 组各取一份。标签仅用于打分和诊断，不用测试标签决定单条序列适用的分支、窗口或阈值。开发和测试分开打分，完整回执含原始浮点数。多次对同一测试集做探索存在选择偏差。</p>
<p><b>原序列路径。</b> 对 d ∈ {1, 2, 4, 8, 16, 32}，先在完整时间轴逐通道按 d 点无重叠分组，取每块有效长度内的均值，保留末尾短块，时间坐标为首末样本下标的中点。每路以 2,048 点窗口、512 步长切分，末窗向末尾对齐，短序列用实际长度。归一化与原 checkpoint 推理一致。各窗内部保留 1×、8×、32× 分支，按下文公式合并。重叠点等权平均合成 logit，在块中心间线性插值到原时间轴，两端持有最近值。得到六条等长曲线后做外层操作。</p>
<p><b>差分路径。</b> 对上述每个 d 的相邻块均值做后项减前项，时间坐标取相邻两个块中心的中点。若只剩一个块，使用同形零向量。向相同权重输入变化量，重复同一套切窗与对齐。两路最终分数分别取整条时间轴的中秩，随后按指定运算合并。依赖全序列分布，属于离线推理。</p>
<p><b>截尾与四次幂均值。</b> 每个时刻把原序列的六条 Softplus 分数排序，去掉最大和最小各一项，保留四项求均值 A。差分的六条分数取均值 B。对 A、B 分别算 R(v) = (严格更小的点数 + 同值点数 / 2) / T。输出 [(R(A)⁴ + R(B)⁴) / 2]⁽¹ᐟ⁴⁾。两路中任一路明显领先时，四次幂相对均方根保留更多信号，同时仍允许另一条路径改变排序。</p>""".replace('；','。')
    for title,mod,ks in [('粗分支校准的 10 种方法',bn,K),('两路合并的 13 种方法',fp,P)]:
        lead=mod.describe(next(iter(ks))).split('\n\n')[0]
        txt+=details(title,'<p>'+e(lead)+'</p>'+''.join('<p><b>'+e(v)+'</b>　'+e(mod.describe(k).split('\n\n')[-1])+'</p>'for k,v in ks.items()))
    check=D/'check.json'
    if check.exists():
        a=read(check)
        if a.get('ok') and a.get('done'):
            txt+=f"<p>截尾与四次幂均值的独立计分复核已通过 {a['n']} 条，最大绝对误差 {a['max_abs']:.3g}。其中 {a['official_n']} 条另用官方原始实现核对，最大绝对误差 {a['official_max_abs']:.3g}。</p>"
        elif a.get('done'):txt+='<p>独立复核存在差异，暂勿引用该候选。</p>'
    ver=D/'joint-verified.json'
    if ver.is_file() and (jv:=read(ver)).get('ok'):
        txt+=f"<p>独立外融合组最高值 {pct(jv['mean'])}% 的 {jv['n']} 条交叉计分完成，最大绝对误差 {jv['max_abs']:.3g}。</p>"
    txt+='<p>部署的模型提交为 <code>'+MR+'</code>，原始权重 SHA-256 为 <code>'+PR['checkpoint']+'</code>。当前已评分文件的双均值回放对照最大误差为 '+str(max(s.get('maxerr_raw',0.),s.get('maxerr_twin',0.)))+'。</p>'
    txt+='<p class="f51-links">'+''.join(f'<a href="{f}">{f}</a>' for f in ['branch_dump.py','head_probe.py','neural50.py','fusion_ops.py','branch_normalize.py','fusion_pair.py','fusion_eval.py','fusion_extra.py','fusion_joint.py','replay_readout.py','fusion_balance.py','balance_check.py','fusion_cross.py','fusion_order.py','fusion_joint_check.py','vusgrid.py','fusion_check.py','fusion_summary.py','fusion51/status.json','fusion51/dev-selection.json','fusion51/orig_probe.json','fusion51/check.json','fusion51/plan.json','fusion51/added.json','fusion51/joint.json','fusion51/balance.json','fusion51/balance-verified.json','fusion51/order.json','fusion51/joint-verified.json'] if script(HERE/f).is_file())+'</p></section>'
    return txt
def render(table):
    s=summary()
    events=''
    if Path(__file__).with_name('balance_events_show.py').is_file() and (D/'balance-events.json').is_file():
        import balance_events_show
        events=balance_events_show.render(table)
    cross=''
    if s['sizes'].get('cross')==180:
        keys=('ptrim/level8','trim/contrast4','trim/level4','ptrim/equal8')
        rows=[[I[i]]+[pct(find(s,'cross',i,k)['mean']) for k in keys]for i in I]
        cross='<section id="robust-inner"><h2>在两组高分外融合上替换内部读出</h2>'+table('固定差分路为双均值，原路的 14 种内层算子逐行比较。单位为 VUS-PR 百分数。',['原路内部','概率截尾 · 原路双份 L8 ↑','证据截尾 · 自适应 L4 ↑','证据截尾 · 原路双份 L4 ↑','概率截尾 · 等权 L8 ↑'],rows)+'</section>'
    return intro(s,table)+heads(s,table)+balance_public.render(s,table)+cross+events+fusion_grid_html.html_grid(s)+ranktable(s,table)+fusion_math.render()
