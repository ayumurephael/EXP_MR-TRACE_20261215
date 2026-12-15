"""Aggregate ATF diagnostics without importing the model, torch or data."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

def read_and_check(path, script):
    report = json.loads(path.read_text(encoding='utf-8'))
    if script is not None:
        assert hashlib.sha256(script.read_bytes()).hexdigest() == report['source_sha256']
    rows = report['rows']
    assert len(rows) == 12
    for r in rows.values():
        assert r['baseline_max_error'] < 1e-5
        for g in r['gates'].values():
            assert abs(sum(g)-1) < 1e-5
        for control in r['controls'].values():
            assert 0 <= control['changed'] <= 2048
    return report

def summary(data):
    real = [x for name,x in data['rows'].items() if name[0].isdigit()]
    assert len(real)==9
    means = {}
    for first in ('all_dev','023','040','120'):
        block = real if first=='all_dev' else [x for name,x in data['rows'].items() if name.startswith(first+'_')]
        assert len(block)==(9 if first=='all_dev' else 3)
        def avg(fn):
            return mean(fn(row) for row in block)
        means[first] = dict(
            controls={name: {
                'mean_abs_logit':avg(lambda r: r['controls'][name]['mae']),
                'mean_abs_percentile_points':100*avg(lambda r:r['controls'][name]['rank_mae']),
                'max_abs_logit':max(r['controls'][name]['maximum'] for r in block),
                'changed_count':sum(r['controls'][name]['changed'] for r in block),
            } for name in block[0]['controls']},
            gates={name:[mean(col) for col in zip(*(r['gates'][name] for r in block))]
                   for name in block[0]['gates']},
            swaps={name:dict(logit=avg(lambda r:r['swaps'][name]['mean']),
                             std=avg(lambda r:r['swaps'][name]['std']),
                             max_logit=max(r['swaps'][name]['high'] for r in block))
                   for name in block[0]['swaps']},
        )
    grad = {}
    for tag,row in data['rows'].items():
        if 'gradient' not in row:
            continue
        g = row['gradient']
        grad[tag]={}
        for d in (1,8,32):
            k = f'head_{d}_weight'
            j = f'head_{d}_bias'
            grad[tag][str(d)] = dict(joint=g['joint'][k], plus_aux=g['plus_aux'][k],
                                      bias_joint=g['joint'][j], bias_plus_aux=g['plus_aux'][j],
                                      relative_to_1=g['joint'][k]/g['joint']['head_1_weight'],
                                      aux_fold_change=g['plus_aux'][k]/g['joint'][k] if g['joint'][k]>0 else None)
    return dict(control=means,grad=grad)

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt', type=Path)
    parser.add_argument('--script', type=Path, default=Path(__file__).with_name('atf_probe.py'))
    parser.add_argument('--out',type=Path)
    opt = parser.parse_args()
    results=summary(read_and_check(opt.receipt,opt.script))
    text=json.dumps(results,ensure_ascii=False,allow_nan=False,indent=2)
    if opt.out:
        opt.out.write_text(text+'\n',encoding='utf8')
    else:
        print(text)