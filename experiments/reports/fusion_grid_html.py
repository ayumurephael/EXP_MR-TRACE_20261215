"""Self-contained, scoped fusion heatmaps for the frozen TRACE report."""
from html import escape
from math import isfinite, sqrt


_CSS = """
<style>
#fusion-grid{min-width:0;font-variant-numeric:tabular-nums}
#fusion-grid [hidden]{display:none!important}
#fusion-grid [role=tablist]{display:flex;gap:6px 18px;flex-wrap:wrap;border-bottom:1px solid #bfcece}
#fusion-grid [role=tab]{border:0;border-bottom:3px solid transparent;margin:0 0 -1px;padding:9px 3px;
  color:#405965;background:none;font-size:16px;font-weight:500;cursor:pointer;line-height:1.45}
#fusion-grid [role=tab] small{color:#566873;font-size:13px;padding-left:.5em}
#fusion-grid [role=tab][aria-selected=true]{color:#075748;border-color:#126656;font-weight:700}
#fusion-grid [role=tab]:hover{background:#eef5f3}
#fusion-grid :focus-visible{outline:2px solid #186998;outline-offset:-2px}
#fusion-grid .fg-strip{display:flex;flex-wrap:wrap;align-items:center;gap:.3em 1.15em;margin:.8em 0;
  font-size:15px;color:#39505a}
#fusion-grid .fg-strip strong{color:#183440}
#fusion-grid .fg-key{display:inline-flex;align-items:center;gap:.4em;margin-left:auto}
#fusion-grid .fg-key i{width:86px;height:10px;background:linear-gradient(90deg,#f1c0ac,#f5f7f7,#8bcbb8)}
#fusion-grid .fg-scroll{max-width:100%;max-height:76vh;overflow:auto;overscroll-behavior-x:contain;border-block:2px solid #192529}
#fusion-grid table{width:100%;border-spacing:0;border-collapse:separate;table-layout:auto;text-align:center}
#fusion-grid th{min-width:88px;max-width:148px;overflow-wrap:anywhere;line-height:1.35;padding:.6rem .4rem;
  font-size:15px;background:white;color:#183440}
#fusion-grid th:first-child{position:sticky;left:0;z-index:1;text-align:left;min-width:108px;
  border-right:1px solid #a3b8ba}
#fusion-grid thead th{position:sticky;top:0;z-index:2;border-bottom:1px solid #647d80}
#fusion-grid thead th:first-child{z-index:3}
#fusion-grid tbody th{border-bottom:1px solid #e8eeee}
#fusion-grid td{white-space:nowrap;line-height:1.22;padding:.42rem .3rem;
  font-size:17px;color:#163542;border:1px solid white;text-align:center}
#fusion-grid td small{display:block;font-size:14px;margin-top:2px;color:#3b5561}
#fusion-grid .fg-up small{color:#084e3f}
#fusion-grid .fg-down small{color:#7a321e}
#fusion-grid td.fg-ref{box-shadow:inset 0 0 0 1.5px #4e6470}
#fusion-grid .fg-first{color:#9e1426;font-weight:700}
#fusion-grid .fg-second{color:#143e96;text-decoration:underline;text-underline-offset:3px}
#fusion-grid .fg-wait{padding:1em;background:#f3f7f6;color:#405965;margin:1em 0}
#fusion-grid .fg-scroll td:hover{outline:2px solid #234a56;outline-offset:-2px}
@media(max-width:700px){
 #fusion-grid [role=tablist]{gap:4px 12px}
 #fusion-grid [role=tab]{font-size:14px}
 #fusion-grid .fg-key{margin-left:0}
 #fusion-grid th,#fusion-grid th:first-child{min-width:82px;max-width:98px;font-size:14px}
 #fusion-grid td{font-size:16px;padding:.35rem .25rem}
}
@media print{
 #fusion-grid [role=tablist]{display:none}
 #fusion-grid [role=tabpanel][hidden]{display:block!important}
 #fusion-grid [role=tabpanel]{break-inside:avoid}
 #fusion-grid .fg-scroll{overflow:visible;max-height:none}
 #fusion-grid table{table-layout:fixed}
 #fusion-grid td,#fusion-grid th,#fusion-grid th:first-child,#fusion-grid td small{font-size:8pt;min-width:0;padding:2px}
}
</style>"""


_SCRIPT = """
<script>
(()=>{
  const root=document.currentScript.parentElement;
  const tabs=Array.from(root.querySelectorAll('[role=tab]'));
  const panels=root.querySelectorAll('[role=tabpanel]');
  function select(i){
    tabs.forEach((tab,j)=>{
      tab.setAttribute('aria-selected',String(i===j));
      tab.tabIndex=i===j?0:-1;
      panels[j].hidden=i!==j;
    });
    tabs[i].focus({preventScroll:true});
  }
  tabs.forEach((tab,i)=>{
    tab.addEventListener('click',()=>select(i));
    tab.addEventListener('keydown',e=>{
      const k=e.key;
      if(!['ArrowRight','ArrowLeft','Home','End'].includes(k))return;
      e.preventDefault();
      select(k==='Home'?0:k==='End'?tabs.length-1:(i+(k==='ArrowRight'?1:-1)+tabs.length)%tabs.length);
    });
  });
})();
</script>"""


def _matrix(block, inner, outer):
    """Only render a complete rectangle, including its own reference."""
    if block.get("n") != 180 or "mean" not in inner or "mean" not in outer:
        return None
    values = {}
    for i in inner:
        for j in outer:
            value = (block.get("grid") or {}).get(i, {}).get(j)
            if value is None or not isfinite(value) or not 0 <= value <= 1:
                return None
            values[i, j] = float(value)
    return values


def _color(delta, span):
    # Signed square-root intensity keeps weak differences visible on wide grids.
    amount = sqrt(abs(delta) / span) if span else 0.0
    end = (139, 203, 184) if delta > 0 else (241, 192, 172)
    channels = (round(a + amount * (b - a)) for a, b in zip((245, 247, 247), end))
    return "#" + "".join(f"{c:02x}" for c in channels)


def _table(label, values, inner, outer):
    ref = values["mean", "mean"]
    span = max(abs(x - ref) for x in values.values())
    ranks = sorted(set(values.values()), reverse=True)[:2]
    styles = dict(zip(ranks, ("fg-first", "fg-second")))
    out = [
        '<div class="fg-strip">',
        f'<strong>{label}　·　180 条</strong>',
        f'<span>{escape(inner["mean"])} × {escape(outer["mean"])}　<b>{100*ref:.4f}%</b></span>',
        f'<span class="fg-first">最高 {100*ranks[0]:.4f}%</span>',
    ]
    if len(ranks) > 1:
        out.append(f'<span class="fg-second">次高 {100*ranks[1]:.4f}%</span>')
    if span:
        out.append('<span class="fg-key">降低<i aria-hidden="true"></i>提高</span>')
    out += [
        '</div><div class="fg-scroll" role="region" aria-label="融合矩阵，可横向滚动" tabindex="0">',
        f'<table aria-label="{label}，VUS-PR 百分数与相对双均值的百分点变化">',
        '<thead><tr><th scope="col">内层 ↓<br>外层 →</th>',
        *(f'<th scope="col">{escape(v)}</th>' for v in outer.values()),
        '</tr></thead><tbody>',
    ]
    for i, row in inner.items():
        out.append(f'<tr><th scope="row">{escape(row)}</th>')
        for j, col in outer.items():
            x = values[i, j]
            delta = x - ref
            diff = f"{100*delta:+.4f}" if abs(delta) >= 5e-7 else "0.0000"
            style = "fg-up" if delta > 0 else "fg-down" if delta < 0 else ""
            if (i, j) == ("mean", "mean"):
                style += " fg-ref"
            title = f"{escape(row)} × {escape(col)}　{100*x:.6f}%　Δ {100*delta:+.6f} 个百分点"
            out.append(
                f'<td class="{style}" style="background:{_color(delta,span)}" title="{title}">'
                f'<span class="{styles.get(x,"")}">{100*x:.4f}</span><small>{diff}</small></td>'
            )
        out.append("</tr>")
    return "".join(out) + "</tbody></table></div>"


def html_grid(summary):
    """Return one embeddable section. Pending blocks do not expose partial scores."""
    summary = summary or {}
    inner, outer = summary.get("inner", {}), summary.get("outer", {})
    modes, blocks = summary.get("modes", {}), summary.get("blocks", {})
    start = '<section id="fusion-grid"><h2>内外融合组合对照</h2>' + _CSS
    if not modes:
        return start + '<p class="fg-wait">正在等待融合实验的首批回执。</p></section>'
    matrices = [_matrix(blocks.get(k, {}), inner, outer) for k in modes]
    active = next((i for i, m in enumerate(matrices) if m is not None), 0)
    tabs, panels = [], []
    for i, (key, name) in enumerate(modes.items()):
        label = escape(name)
        n = int(blocks.get(key, {}).get("n", 0))
        matrix = matrices[i]
        progress = f"<small>{n}/180</small>" if matrix is None else ""
        tabs.append(
            f'<button type="button" role="tab" id="fg-tab-{i}" aria-controls="fg-panel-{i}" '
            f'aria-selected="{str(i==active).lower()}" tabindex="{0 if i==active else -1}">'
            f'{label}{progress}</button>'
        )
        if matrix is None:
            body = f'<p class="fg-wait">{label} 已收齐 {n} / 180 条，待全量结果校验后显示。</p>'
        else:
            body = _table(label, matrix, inner, outer)
        panels.append(
            f'<div role="tabpanel" id="fg-panel-{i}" aria-labelledby="fg-tab-{i}"'
            f'{" hidden" if i!=active else ""}>{body}</div>'
        )
    return (
        start
        + '<p>每格上行为 VUS-PR ↑（%），下行为相对本页签双均值基准的变化（百分点）。'
        '方框标出基准，底色越深表示变化幅度越大。各页签独立着色，按未舍入值排名，并列共享名次。</p>'
        + '<div role="tablist" aria-label="融合模式">' + "".join(tabs) + '</div>'
        + "".join(panels) + _SCRIPT + "</section>"
    )
