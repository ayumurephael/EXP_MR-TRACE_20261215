"""Offline event audit of four frozen scores, on the same 180 scored series.

Run python -B experiments/run.py balance_events from the repository root.
No fitting or inference choices depend on labels. The two FPR budgets are
retrospective diagnostics, not deployable thresholds.
"""
from __future__ import annotations

import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
from pathlib import Path

import numpy as np
from base import HERE, emit, read, sha, taskdir
from fusion_check import _raw, _delta
from fusion_ops import pair
from frozen_fusion import combine

D = HERE/'fusion51'
KEYS = ('base', 'rms', 'ptrim/level8', 'trim/contrast4')
FOCUS = ('182', '199', '115', '172', '193')


def _bounds(mask):
    changes = np.diff(np.r_[np.int8(0), mask.astype(np.int8), np.int8(0)])
    return np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)


def _sum(v, left, right):
    a = np.empty(len(v)+1, dtype=np.float64 if v.dtype.kind == 'f' else np.int64)
    a[0] = 0
    np.cumsum(v, dtype=a.dtype, out=a[1:])
    return a[right]-a[left]


def _audit(y, scores, fn, alarm):
    start, stop = _bounds(y)
    n = stop-start
    first = start+(n+2)//3
    second = start+(2*n+2)//3
    lo = np.array([start, first, second])
    hi = np.array([first, second, stop])
    long = n >= 512
    tie = np.random.Generator(np.random.PCG64(
        int.from_bytes(hashlib.sha256(fn.encode()).digest()[:8], 'big'))).permutation(len(y))
    events = dict(intervals=np.column_stack([start, stop]).tolist(), values={})
    counts = [int((second-first)[long].sum()), int(n[~long].sum()), int(long.sum())]
    which = {'long': long, 'short': ~long}
    strata = {}
    for name, keep in which.items():
        strata[name] = dict(events=int(keep.sum()), eligible=int((keep & (n >= 3)).sum()),
                             lengths=(hi[:, keep]-lo[:, keep]).sum(1).tolist(), methods={})
    focus = fn[:3] in FOCUS
    figure = None
    if focus:
        i = int(n.argmax())
        bounds = start[i] + np.arange(min(60, n[i])+1)*n[i]//min(60, n[i])
        figure = dict(interval=[int(start[i]), int(stop[i])], bins=bounds.tolist(), values={})
    checks = {}
    for key, v in scores.items():
        diag = []
        if not np.isfinite(v).all() or len(v) != len(y):
            raise ValueError((fn, key, 'nonfinite or bad shape'))
        # Relative positions against normal observations make branch units
        # comparable for diagnosis. They never enter the alarm decision.
        normal = np.sort(v[~y])
        pct = (normal.searchsorted(v, side='left') + normal.searchsorted(v, side='right'))/(2.*len(normal))
        raw_sum = _sum(v, lo, hi)
        pct_sum = _sum(pct, lo, hi)
        for name, keep in which.items():
            strata[name]['methods'][key] = dict(
                score=raw_sum[:, keep].sum(1).tolist(), normal_rank=pct_sum[:, keep].sum(1).tolist())
        if focus:
            figure['values'][key] = {}
        details = []
        for budget in (1, 5):
            hit = alarm(v, y, tie, budget)
            if int(hit[~y].sum()) != len(normal)*budget//100:
                raise ArithmeticError((fn, key, budget, 'normal budget'))
            points = _sum(hit, lo, hi)
            total = points.sum(0)
            found = total > 0
            center_empty = (points[1] == 0) & (n >= 3)
            diag.extend([int(points[1, long].sum()), int(total[~long].sum()),
                         int((found & center_empty & long).sum())])
            # Every miss run is bounded by this event, a hit or the series end.
            ml, mr = _bounds(y & ~hit)
            loc = np.searchsorted(start, ml, side='right')-1
            longest = np.zeros(len(n), dtype=np.int64)
            np.maximum.at(longest, loc, mr-ml)
            details.extend([total, points[1], longest])
            for name, keep in which.items():
                included = keep[loc]
                start_max = None
                if included.any():
                    j = np.flatnonzero(included)[(mr-ml)[included].argmax()]
                    start_max = int(ml[j])
                strata[name]['methods'][key][str(budget)] = dict(
                    found=int((found & keep).sum()), empty=int((center_empty & keep).sum()),
                    blind=int((found & center_empty & keep).sum()),
                    hit=points[:, keep].sum(1).tolist(),
                    worst=int(longest[keep].max(initial=0)), worst_at=start_max,
                    sum_gap=int(longest[keep].sum()),
                    relative_gap=float((longest[keep]/n[keep]).sum()))
            if focus:
                figure['values'][key][str(budget)] = _sum(hit, bounds[:-1], bounds[1:]).tolist()
        events['values'][key] = np.stack(details, axis=1).tolist()
        checks[key] = diag
    return dict(counts=counts, strata=strata, events=events, figure=figure, diag=checks)


def _one(job):
    from fusion_eval import grade, alarm, output
    row, verified, signs = job
    fn = row['file']
    sig = Path(fn).stem+'.json'
    bal = read(D/'balance-scores'/'eva'/sig)
    old = read(output('outer', 'eva', row))
    ref = read(output('pair', 'eva', row))
    for record, ident in zip((bal, old, ref), ('balance', 'plan', 'added')):
        if (record['file'], record['source'], record['sign']) != (fn, bal['source'], signs[ident]):
            raise ValueError((fn, ident, 'receipt mismatch'))
    z, h = _raw(row), _delta(row, 'mean')
    b = sum(np.logaddexp(0., v) for v in z)/6.
    scores = dict(base=b, rms=pair(b, h), **combine(z, h))
    if tuple(scores) != KEYS:
        raise ValueError('unexpected methods')
    hashes = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in scores.items()}
    if hashes['base'] != row['score_sha256']:
        raise ValueError((fn, 'baseline hash'))
    for k in KEYS[2:]:
        if hashes[k] != verified['values'][k]['sha']:
            raise ValueError((fn, k, 'prediction hash'))
    y, period = grade.observed(row)
    assert len(y) == row['n'] and period == row['period']
    result = _audit(y.astype(bool), scores, fn, alarm)
    if not result['counts'] == bal['counts'] == old['counts'] == ref['counts']:
        raise ArithmeticError((fn, 'event counts'))
    check = result['diag']
    if check['base'] != old['diag']['raw']['mean']['mean']:
        raise ArithmeticError((fn, 'raw diagnostics'))
    if not (check['rms'] == ref['diag']['pair']['mean']['rms']
            == bal['diag']['balance']['mean']['equal2'] == old['diag']['mix']['mean']['mean']):
        raise ArithmeticError((fn, 'RMS diagnostics'))
    vus = dict(base=row['metrics']['VUS-PR'], rms=ref['data']['pair']['mean']['rms'])
    for k in KEYS[2:]:
        a, op = k.split('/')
        if check[k] != bal['diag']['balance'][a][op]:
            raise ArithmeticError((fn, k, 'balance diagnostics'))
        vus[k] = bal['data']['balance'][a][op]
        if abs(vus[k]-verified['values'][k]['actual']) > 1e-9:
            raise ArithmeticError((fn, k, 'verified VUS-PR'))
    return dict(file=fn, source=bal['source'], n=row['n'], hashes=hashes, vus=vus, **result)


def main():
    import a100  # switch to the local benchmark copy before importing grade
    from fusion_eval import grade
    release = read(taskdir('mr', 22000)/'summary.json')
    rows = release['series']
    plans = {k: read(D/(k+'.json')) for k in ('balance', 'plan', 'added')}
    signs = {k: v['sign'] for k, v in plans.items()}
    valid = read(D/'balance-verified.json')
    ref = {r['file']: r for r in valid['rows']}
    assert valid['ok'] and len(rows) == len(ref) == len({r['file'] for r in rows}) == 180
    assert release['checkpoint_sha256'] == plans['plan']['checkpoint']
    assert plans['balance']['parent'] == plans['added']['parent'] == signs['plan']
    assert sha(HERE/'fusion_balance.py') == plans['balance']['sha']['fusion_balance.py']
    assert sha(HERE/'fusion_eval.py') == plans['plan']['sha']['fusion_eval.py']
    jobs = [(r, ref[r['file']], signs) for r in sorted(rows, key=lambda r: -r['n'])]
    with ProcessPoolExecutor(max_workers=8) as pool:
        out = []
        for result in pool.map(_one, jobs, chunksize=1):
            out.append(result)
            if len(out) % 30 == 0:
                print('events', len(out), flush=True)
    out.sort(key=lambda r: r['file'])
    methods = ('fusion_eval.py', 'fusion_check.py', 'frozen_fusion.py', 'fusion_balance.py',
               'fusion_ops.py', 'balance_events.py', 'grade.py')
    result = dict(version=1, ok=True, n=len(out), utc=datetime.now(timezone.utc).isoformat(),
                  checkpoint=release['checkpoint_sha256'], signs=signs, keys=KEYS,
                  sha={k: sha(HERE/k) for k in methods}, focus=FOCUS,
                  event_columns=['hit_points_1', 'mid_hit_points_1', 'longest_miss_1',
                                 'hit_points_5', 'mid_hit_points_5', 'longest_miss_5'],
                  intervals='zero-based, stop exclusive', rows=out)
    emit(D/'balance-events.json', result)
    print('verified', len(out), 'files', sum(len(r['events']['intervals']) for r in out), 'events', flush=True)


if __name__ == '__main__':
    main()
