"""Render the compact event-level audit. No browser scripts or data fetches."""
from __future__ import annotations

from html import escape
from pathlib import Path
import json

P = Path.cwd()/'fusion51'/'balance-events.json'
KEYS = ('base', 'rms', 'ptrim/level8', 'trim/contrast4')
NAMES = ('原 MR', '双路 RMS', '概率截尾 L8', '自适应 L4')
FOCUS = ('182', '199', '115', '172', '193')
GROUP = {'long': '长事件', 'short': '短事件'}


def _pct(a, n):
    return f'{100*a/n:.2f}' if n else '—'


def _phase(a, n):
    return ' / '.join(_pct(t, m) for t, m in zip(a, n))


def _aggregate(rows, group, k, p):
    seg = [r['strata'][group] for r in rows]
    methods = [t['methods'][k] for t in seg]
    data = [d[str(p)] for d in methods]
    result = {key: sum(d[key] for d in data) for key in
              ('found', 'empty', 'blind', 'sum_gap', 'relative_gap')}
    for key in ('events', 'eligible'):
        result[key] = sum(t[key] for t in seg)
    for source, key in ((data, 'hit'), (seg, 'lengths'), (methods, 'score'), (methods, 'normal_rank')):
        result[key] = [sum(a[key][j] for a in source) for j in range(3)]
    m = max(range(len(data)), key=lambda i: data[i]['worst'])
    result.update(worst=data[m]['worst'], file=rows[m]['file'][:3], at=data[m]['worst_at'])
    return result


def _rate(d, center):
    a, n = d['hit'], d['lengths']
    if center:
        return a[1]/n[1] if n[1] else None
    return sum(a)/sum(n) if sum(n) else None


def _delta(rows, group, key, p):
    rates = [_rate(_aggregate(rows, group, k, p), group == 'long') for k in ('rms', key)]
    return '—' if None in rates else f'{100*(rates[1]-rates[0]):+.2f}'


def _summary(table, rows):
    controls, phases = [], []
    for g in GROUP:
        for budget in (1, 5):
            for k, title in zip(KEYS, NAMES):
                d = _aggregate(rows, g, k, budget)
                lengths = d['lengths']
                count = d['events']
                gap = f'{d["worst"]:,} · {d["file"]}' if d['worst'] else '0'
                controls.append([GROUP[g], f'{budget}%', title,
                                 f'{d["found"]:,} / {count:,}', _pct(sum(d['hit']), sum(lengths)),
                                 _phase(d['hit'], lengths), f'{d["empty"]:,} / {d["eligible"]:,}',
                                 f'{d["blind"]:,}', _pct(d['relative_gap'], count), gap])
                if budget == 1:
                    raw = ' / '.join(f'{x/n:.4f}' if n else '—' for x, n in zip(d['score'], lengths))
                    phases.append([GROUP[g], title, raw, _phase(d['normal_rank'], lengths),
                                   ' / '.join(f'{n:,}' for n in lengths)])
    return (table('同一正常点误报预算下的全部事件。覆盖和漏报占比用百分数表示。最长漏报格给出点数和文件编号。',
                  ['事件', '预算', '方法', '命中事件 ↑', '点覆盖 ↑', '前 / 中 / 后覆盖 ↑',
                   '中段全空 ↓', '命中但中段空 ↓', '平均最长漏段占比 ↓', '最长漏报 ↓'], controls)
            + '<details><summary>查看前中后三段的异常原分数与正常点百分位</summary>'
            + '<p>分数按对应时间点汇总求均值。原 MR 取六条 Softplus 均值，其他三条取两路的秩融合值，原分数量纲不同。'
              '为便于比较，在各文件内计算严格低于该点分数的正常点个数，加同分正常点个数的一半，再除以正常点总数。'
              '正常点百分位只用于解释排序，不用于计算报警。两项均不随预算改变。</p>'
            + table('按事件第三等分位置比较得分。每列均从左至右为前、中、后。',
                    ['事件', '方法', '平均原分数 ↑', '正常点平均百分位 ↑', '计入点数'], phases)
            + '</details>')


def _figure(row):
    """Two nested budget bars in each interval. Never interpolate predictions."""
    fig = row['figure']
    start, end = fig['interval']
    edges = fig['bins']
    span = end-start
    x0, width = 142, 680
    def pos(v):
        return x0+width*(v-start)/span
    label = f'{row["file"][:3]} 号最长事件，{span:,} 点，分段报警覆盖率'
    parts = [f'<figure><figcaption><b>{label}</b></figcaption><div class="be-scroll">'
             f'<svg role="img" aria-label="{label}" viewBox="0 0 1000 230" xmlns="http://www.w3.org/2000/svg">',
             '<rect x="142" y="5" width="13" height="10" fill="#145778"/>',
             '<text x="160" y="15">1% 预算</text>',
             '<rect x="270" y="5" width="13" height="10" fill="#9dd8c6"/>',
             '<text x="288" y="15">5% 预算</text>',
             '<text x="510" y="15">各行高度为 0–100% 覆盖率</text>',
             '<text x="834" y="15">全事件 1% / 5%</text>']
    for r, (key, title) in enumerate(zip(KEYS, NAMES)):
        data = fig['values'][key]
        bottom = 60 + r*44
        parts += [f'<text x="6" y="{bottom-10}">{title}</text>',
                  f'<rect x="{x0}" y="{bottom-32}" width="{width}" height="32" fill="#eef3f6"/>']
        for p, color in [('5', '#9dd8c6'), ('1', '#145778')]:
            path = []
            for a, b, hits in zip(edges, edges[1:], data[p]):
                if hits:
                    path.append(f'M{pos(a):.2f},{bottom}V{bottom-32*hits/(b-a):.2f}H{pos(b):.2f}V{bottom}Z')
            if path:
                parts.append(f'<path d="{"".join(path)}" fill="{color}"/>')
        txt = ' / '.join(f'{100*sum(data[p])/span:.1f}%' for p in ('1','5'))
        parts.append(f'<text x="834" y="{bottom-10}">{txt}</text>')
    for v in (start, start+(span+2)//3, start+(2*span+2)//3, end):
        x = pos(v)
        parts.append(f'<path d="M{x:.2f} 24V197" stroke="#637686" stroke-dasharray="3 3"/>'
                     f'<text x="{x:.2f}" y="216" text-anchor="middle">{v:,}</text>')
    return ''.join(parts)+'</svg></div></figure>'


def _focus(table, rows):
    index = {r['file'][:3]: r for r in rows}
    text = ['<h3>五条指定序列，报警集中在哪一段</h3>',
            '<p>每幅图只取该文件中最长的真实事件，并列取最早的一起。横轴为清洗后从零起算的样本位置，右端不含。'
            '两条内部虚线标出第三等分点。将事件按时间连续分成至多 60 份，每格高度表示该段真实异常点中被报出的比例。'
            '深蓝为 1% 预算，浅绿为放宽到 5% 后多覆盖的部分。灰底表示漏报。下表统计该文件所有长事件，不限于图中一例。</p>']
    for identifier in FOCUS:
        row = index[identifier]
        source = escape(row['source'])
        head = [f'<h4>{identifier} · {source}</h4>']
        vus, lines = row['vus'], []
        for k, title in zip(KEYS, NAMES):
            one, five = (_aggregate([row], 'long', k, p) for p in (1,5))
            lines.append([title, f'{100*vus[k]:.3f}',
                          f'{one["found"]}/{one["events"]} · {five["found"]}/{five["events"]}',
                          _phase(one['hit'], one['lengths']), _phase(five['hit'], five['lengths']),
                          f'{one["blind"]} / {five["blind"]}', f'{one["worst"]:,} / {five["worst"]:,}'])
        head.append(_figure(row))
        a, b = (_delta([row], 'long', k, 1) for k in KEYS[2:])
        c, d = (_delta([row], 'long', k, 5) for k in KEYS[2:])
        head.append(f'<p>相对双路 RMS，概率截尾 L8 和自适应 L4 的长事件中段覆盖率在 1% 预算下分别变化 '
                    f'<b>{a}、{b}</b> 个百分点，在 5% 预算下分别变化 <b>{c}、{d}</b> 个百分点。</p>')
        head.append(table('文件 '+escape(row['file'])+'。含两种预算的格子按 1%、5% 排列。',
                          ['方法','文件 VUS-PR ↑','长事件命中 ↑','前 / 中 / 后覆盖 1% ↑',
                           '前 / 中 / 后覆盖 5% ↑','命中但中段空 ↓','最长漏报 ↓'], lines))
        text.extend(head)
    return ''.join(text)


def _sources(table, rows):
    groups = {}
    for row in rows:
        groups.setdefault(row['source'], []).append(row)
    lines = []
    for name, subset in sorted(groups.items()):
        counts = [sum(r['strata'][g]['events'] for r in subset) for g in GROUP]
        v = [f'{100*sum(r["vus"][k]-r["vus"]["rms"] for r in subset)/len(subset):+.2f}' for k in KEYS[2:]]
        gains = [' / '.join(_delta(subset, g, k, p) for k in KEYS[2:]) for g in GROUP for p in (1,5)]
        lines.append([escape(name), len(subset), f'{counts[0]:,} / {counts[1]:,}', ' / '.join(v), *gains])
    return ('<h3>跨来源核对，整体提分和区间覆盖是否同行</h3>'
            '<p>差值均为相对双路 RMS 的百分点。每格先给概率截尾 L8，再给自适应 L4。VUS-PR 在来源内按文件等权，'
            '持续异常看所有长事件的中段点，短异常看全部短事件点。破折号表示没有对应的真实事件。</p>'
            + table('所有来源，两个候选在同一批文件上比较。',
                    ['来源', '文件', '长 / 短事件', 'Δ VUS-PR ↑', '中段 1% Δ ↑', '中段 5% Δ ↑',
                     '短异常 1% Δ ↑', '短异常 5% Δ ↑'], lines))


def render(table):
    """Return a self-contained section, or nothing until all files verify."""
    if not P.is_file():
        return ''
    pack = json.loads(P.read_bytes())
    rows = pack['rows']
    if not pack.get('ok') or len(rows) != 180 or tuple(pack['keys']) != KEYS:
        raise ValueError('incomplete balance event receipt')
    long, short = (_aggregate(rows, g, 'base', 1) for g in GROUP)
    past = _aggregate(rows, 'long', 'rms', 1)
    x, y = (_aggregate(rows, 'long', k, 1) for k in KEYS[2:])
    text = f'''<section id="balance-events">
<style>
#balance-events figure{{margin:1rem 0;padding:.65rem;border:1px solid #d1dfe5}}
#balance-events .be-scroll{{overflow-x:auto}}
#balance-events svg{{display:block;width:100%;height:auto;min-width:710px;max-width:1100px}}
#balance-events svg text{{font:14px "Segoe UI","Microsoft YaHei",sans-serif;fill:#183748;font-variant-numeric:tabular-nums}}
#balance-events h4{{margin:1.5rem 0 .4rem;font-size:1.1em}}
#balance-events p{{max-width:105ch}}
</style>
<h2>超过 50% 后，持续异常是否能被持续识别</h2>
<p>180 条序列共含 <b>{long["events"]:,}</b> 起长事件和 <b>{short["events"]:,}</b> 起短事件。
将误报预算压至正常点的 1%，双路 RMS、概率截尾 L8 和自适应 L4 分别有
<b>{past["blind"]:,}、{x["blind"]:,}、{y["blind"]:,}</b> 起长事件虽然命中，但中段完全没有报警。
相应的中段点覆盖率依次为 {_pct(past["hit"][1],past["lengths"][1])}%、
{_pct(x["hit"][1],x["lengths"][1])}%、{_pct(y["hit"][1],y["lengths"][1])}%。</p>
<p>标签只用于评分和事后诊断。每个文件、每种方法分别在正常点上保留分数最高的 ⌊预算 × 正常点数⌋ 个位置。
同分按文件名 SHA-256 前八字节大端整数初始化的 PCG64 排列处理，所有方法共用同一排列。预算取整为零时只报严格超过正常最大值的点。
这是已知真实标签后的等误报对照，不能当作部署阈值。</p>
<p>相邻异常点合成一个区间。长度 L 至少为 512 点算长事件。前、中、后三段按相对位置 ⌈L/3⌉ 和 ⌈2L/3⌉ 切分。
有一个报警点即为命中。中段全空含整起漏报，命中但中段空只计在其余位置报警的事件，两者均只统计至少三点的区间。
不足三点的区间仍计入事件命中和可用分段的点覆盖。最长漏报在单个真实事件内计算，不跨事件相加。
平均最长漏段占比先将每起最长连续漏报除以该事件长度，再按事件等权平均。</p>'''
    text += _summary(table, rows) + _focus(table, rows) + _sources(table, rows)
    return (text + '<p>已逐文件核对两条候选的 360 条完整分数哈希，并与原均值、双路 RMS 和两条候选的历史分段统计核对。'
            '<a href="balance_events.py">复算程序</a>　<a href="fusion51/balance-events.json">逐事件回执</a>　'
            '<a href="balance_events_show.py">图表代码</a>。逐事件数组依次为两个预算下的报警点数、中段报警点数及最长漏报点数。</p></section>')
