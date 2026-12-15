from html import escape
def results(d):
    lines=[]
    champion=d['champion']
    for r in d['results']:
        a=r['eva'];g=r['dev']
        primary=' · 开发集首选' if champion==r['round'] else ' · 补充对照'
        title=f"第 {r['round']} 轮{primary}"
        rows=''.join(f'<tr><td>{escape(k)}</td><td>{100*v:+.4f}</td></tr>' for k,v in a['by_source'].items())
        extra='对 16k、20k、24k 的每个外倍率分别将已对齐的等效 logit 等权平均，再应用下述规则。' if r['mode']=='avg' else f"锁定 {d['step']:,} 步的单份权重。"
        lines.append(f"""<section class="methods"><h2>{title}</h2><h3>{escape(g['key'])}</h3>
<p>{extra}开发集 VUS-PR 从 {100*g['base']:.4f}% 变为 {100*g['score']:.4f}%，来源等权增量 {100*g['source_gain']:+.4f} 个百分点。固定规则后，逐一删除一个开发来源的最小剩余增量为 {100*g['worst_leave_source']:+.4f} 个百分点。</p>
<p>正式集 180 文件从 {100*a['base']:.4f}% 提升至 <b>{100*a['score']:.4f}%</b>，变化 {100*a['gain']:+.4f} 个百分点。相对原九份权重回顾最高值为 {100*(a['score']-d['best_base']):+.4f} 个百分点。逐文件提升 {a['win']}，持平 {a['n']-a['win']-a['lose']}，退化 {a['lose']}。</p>
<p>{escape(r['method'])}</p><details><summary>按来源查看正式集配对变化</summary><table class="paper"><thead><tr><th>来源</th><th>Δ VUS-PR ↑（百分点）</th></tr></thead><tbody>{rows}</tbody></table></details></section>""")
    n=', '.join(str(v) for v in d['counts'])
    return f"""<section class="methods"><h2>选择与复核</h2>
<p>九份原始权重在正式集的最高值为 {100*d['best_base']:.4f}%。使用从官方 Tuning 去除与 Eva 观测重复项后的 12 个文件，覆盖 7 个来源。在 16k、20k、24k 中，以开发集文件均值和来源均值的算术平均选择 {d['step']:,} 步。文件不按命名、异常率或官方测试成绩选择变体。</p>
<p>共享六倍率和 2,048/512 滑窗。各窗独立做中位数和四分位距归一化，内部按 1、8、32 倍提取特征。重叠窗以等效 logit 平均，按块中心对齐。各轮在开发集考察的规则数依次为 {n}。上一轮的候选按文件平均增益与来源平均增益两者中的较小值排序，再以删除一个来源后的最差增益和文件得分破同分。第二、三轮用此前靠前的规则构造互补融合。每轮仅保留两种平均增益均为正的最高方案。第四轮对固定的三份权重做集成，比较原始读出和历轮保留规则。第五轮将三种不同的统计量直接作为替代网络输入，分别考察四种融合读出，共 12 个候选。</p>
<p>五轮选出的候选和首选身份在正式复核前同时固定。下方仅展示在正式集相对开发集所选单份权重也有提升的做法。补充对照不替代开发集首选。开发集很小，留一来源分析反映固定方案的稳定性，不能保证新数据集上也提升。</p>
<p>锁定文件 SHA-256　<code>{escape(d['locked_sha'])}</code></p></section>"""+''.join(lines)
