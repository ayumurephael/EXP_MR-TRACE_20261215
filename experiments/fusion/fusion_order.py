"""Compare fixed early and late fusion on the same two frozen GPU dumps.

Each receipt contains 3*14*16 late L4 cells and 2*13*6 early cells, all with
the original health diagnostics. No fitting, cutoffs or per-file selection.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_key] = '1'

import numpy as np
import fusion_pair as fp
from base import HERE, emit, read, sha, taskdir
from exploration_rules import _rank
from fusion_ops import DIMS, INNER, OUTER, aligned, pool, reduce, sp
from vusgrid import grade_many

STAGE = 'order'
WORKERS = 10
LATE = ('mix4', 'delta4', 'both4')
EARLY = {'early': 'mean', 'earlymax': 'max'}
REDUCE = ('mean', 'trim', 'rms', 'median', 'max', 'geom')
MODES = {
    'mix4': '原路改融合，差分固定，末端四次幂均值',
    'delta4': '原路固定，差分改融合，末端四次幂均值',
    'both4': '两路同改，末端四次幂均值',
    'early': '内均值，同倍率先合两路，再合外倍率',
    'earlymax': '内最大值，同倍率先合两路，再合外倍率',
}
CELLS = len(LATE)*len(INNER)*len(OUTER) + len(EARLY)*len(fp.PAIRS)*len(REDUCE)


def _fourth(a, b):
    """The inputs are fourth powers of time midranks, already computed."""
    return np.sqrt(np.sqrt((a+b)/2.))


def _late(q, side, b4, h4):
    # Compute each non-baseline time rank just once for all three modes.
    left = {k: _rank(q.pop(k))**4 for k in OUTER}
    right = {k: _rank(side.pop(k))**4 for k in OUTER}
    yield 'mix4', {j: _fourth(left[j], h4) for j in OUTER}
    yield 'delta4', {j: _fourth(b4, right[j]) for j in OUTER}
    yield 'both4', {j: _fourth(left[j], right[j]) for j in OUTER}


def _early(z, inc):
    # Apply Softplus after clock alignment. Each pair ranks only its two
    # aligned series at this resolution, ahead of any across-view reduction.
    views = [fp.combine(sp(a), sp(b)) for a, b in zip(z, inc)]
    if len(views) != len(DIMS) or z.shape != inc.shape:
        raise ValueError('mismatched external timelines')
    for op in fp.PAIRS:
        s = np.stack([view.pop(op) for view in views])
        yield op, {j: reduce(s, j) for j in REDUCE}


def _close(a, b, context):
    if not abs(a-b) < 1.e-9:
        raise ArithmeticError((context, a, b))


def _verify(split, row, data, diag, y, w, z0, b0, h0):
    """Check 16 shared cells and the canonical reference without a dependency wait."""
    from fusion_eval import D, output
    fn = row['file']
    baseline = grade_many(y, {'raw': b0, **fp.combine(b0, h0)}, w)
    for mode in LATE:
        _close(data[mode]['mean']['mean'], baseline['l4'], (fn, mode, 'mean/mean'))
    p = output('pair', split, row)
    if p.is_file():
        old = read(p)
        if old['file'] != fn or old['sign'] != read(D/'added.json')['sign']:
            raise ValueError('incompatible pair controls: '+fn)
        ref = old['data']['pair']
        _close(baseline['rms'], ref['mean']['rms'], (fn, 'pair RMS'))
        if split == 'eva':
            for j in OUTER:
                if old['diag']['pair'][j]['l4'] != diag['mix4']['mean'][j]:
                    raise ArithmeticError((fn, 'pair diagnostics', j))
    else:
        ref = {j: grade_many(y, {'l4': fp.combine(v, h0)['l4']}, w)
               for j, v in pool(z0).items()}
    for j in OUTER:
        _close(data['mix4']['mean'][j], ref[j]['l4'], (fn, 'pair L4', j))
    if split == 'eva':
        expected = read(taskdir('mr', 22000)/'rows'/p.name)['metrics']['VUS-PR']
        _close(baseline['raw'], expected, (fn, 'MR22k'))
        lock = read(HERE/'analysis50/verified-lock.json')
        rms = next(v for f, v, _ in lock['methods'][0]['eva']['pairs'] if f == fn)
        _close(baseline['rms'], rms, (fn, 'verified RMS'))
    # If independent raw x increment receipts already exist, they cover all
    # three late modes at inner mean, including off-diagonal outer operators.
    joint = output('joint', split, row)
    if joint.is_file():
        old = read(joint)
        if old['file'] != fn or old['sign'] != read(D/'joint.json')['sign']:
            raise ValueError('incompatible joint controls: '+fn)
        for j in OUTER:
            for mode, cell in zip(LATE, (j+'/mean', 'mean/'+j, j+'/'+j)):
                _close(data[mode]['mean'][j], old['data']['joint'][cell]['l4'],
                       (fn, 'joint', mode, cell))


def _validate(data, diag):
    if set(data) != set(MODES) or set(diag) != set(MODES):
        raise ValueError('incorrect mode list')
    for m in MODES:
        rows, cols = (INNER, OUTER) if m in LATE else (fp.PAIRS, REDUCE)
        if set(data[m]) != set(rows) or set(diag[m]) != set(rows):
            raise ValueError(('incorrect row list', m))
        for k in rows:
            if set(data[m][k]) != set(cols) or set(diag[m][k]) != set(cols):
                raise ValueError(('incorrect column list', m, k))
            for j in cols:
                if not 0 <= data[m][k][j] <= 1.+1.e-9 or len(diag[m][k][j]) != 6:
                    raise ValueError(('invalid receipt', m, k, j))


def one(job):
    from fusion_eval import existing, grade, health, loadpack, masks, output
    split, row, sign = job
    t0 = time.monotonic()
    fn, n = row['file'], row['n']
    z0, b0, h0 = existing(split, row)
    raw, inc = (loadpack(split, view, row) for view in ('raw', 'increment'))
    y, w = grade.observed(row)
    y = y.astype(bool)
    # Reuse the exact original deterministic tie-breaking and event masks.
    seed = int.from_bytes(hashlib.sha256(fn.encode()).digest()[:8], 'big')
    tie = np.random.Generator(np.random.PCG64(seed)).permutation(n)
    regions = masks(y)
    counts = [int(regions[0].sum()), int(regions[1].sum()), len(regions[2])]
    data = {m: {} for m in MODES}
    diag = {m: {} for m in MODES}

    def put(m, k, bank):
        data[m][k] = grade_many(y, bank, w)
        diag[m][k] = {j: health(v, y, regions, tie) for j, v in bank.items()}

    b4, h4 = _rank(b0)**4, _rank(h0)**4
    for k in INNER:
        z = aligned(raw, n, 'raw', k)
        h = aligned(inc, n, 'increment', k)
        if k == 'mean':
            np.testing.assert_allclose(z, z0, atol=1e-6, rtol=0.)
            z = z0
        q, side = pool(z), pool(h)
        if k == 'mean':
            np.testing.assert_allclose(q['mean'], b0, atol=1e-6, rtol=0.)
            np.testing.assert_allclose(side['mean'], h0, atol=1e-6, rtol=0.)
            # Preserve the exact same ties as in pair and joint.
            q['mean'], side['mean'] = b0, h0
        for mode, bank in _late(q, side, b4, h4):
            put(mode, k, bank)
            del bank
        for mode, match in EARLY.items():
            if k == match:
                for op, bank in _early(z, h):
                    put(mode, op, bank)
                    del bank
        del z, h
    error = max(float(raw['error']), float(inc['error']))
    del raw, inc
    _validate(data, diag)
    _verify(split, row, data, diag, y, w, z0, b0, h0)
    source = read(HERE/'disjoint.json')[fn][2]
    emit(output(STAGE, split, row), dict(file=fn, n=n, source=source, raw_sha=row['source_sha'],
                                         period=w, sign=sign, data=data, diag=diag,
                                         counts=counts, error=error))
    print(STAGE, split, fn, CELLS, round(time.monotonic()-t0, 2), flush=True)


def _plan():
    from fusion_eval import D, META, stamp
    if CELLS != 828 or len(DIMS) != 6:
        raise ValueError('expected 828 cells on six aligned grids')
    files = ('fusion_order.py', 'fusion_pair.py', 'fusion_eval.py', 'fusion_ops.py',
             'vusgrid.py', 'branch_dump.py', 'grade.py', 'base.py', 'exploration_rules.py',
             'dev.json', 'eva.json', 'disjoint.json')
    spec = dict(parent=stamp(), checkpoint=META['checkpoint'], stage=STAGE,
                inner=INNER, outer=OUTER, pairs=fp.PAIRS, modes=MODES, cells=CELLS,
                late=LATE, early=EARLY, early_outer={j: OUTER[j] for j in REDUCE},
                sha={f: sha(HERE/f) for f in files})
    sign = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    dest = D/'order.json'
    if dest.exists():
        if read(dest)['sign'] != sign:
            raise RuntimeError('order plan or files changed')
    else:
        emit(dest, dict(**spec, sign=sign,
                        time=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    return sign


def main():
    from fusion_eval import cache, output
    from explore import data_check
    data_check()
    sign = _plan()
    pending = {}
    for split in ('dev', 'eva'):
        for row in sorted(read(HERE/(split+'.json')), key=lambda r: -r['n']):
            path = output(STAGE, split, row)
            if path.exists():
                old = read(path)
                if old['sign'] != sign or old['file'] != row['file']:
                    raise RuntimeError('stale order receipt: '+str(path))
                _validate(old['data'], old['diag'])
            else:
                pending[path] = (split, row, sign)
    active, attempts = {}, {}
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        while pending or active:
            for path, job in list(pending.items()):
                if len(active) >= WORKERS*2:
                    break
                split, row, _ = job
                if not all(cache(split, view, row).is_file() for view in ('raw', 'increment')):
                    continue
                attempts[path] = attempts.get(path, 0)+1
                active[ex.submit(one, job)] = (path, job)
                del pending[path]
            if not active:
                time.sleep(4)
                continue
            # Do not block scheduling on a long file while new GPU dumps arrive.
            finished, _ = wait(active, timeout=4, return_when=FIRST_COMPLETED)
            for future in finished:
                path, job = active.pop(future)
                try:
                    future.result()
                except Exception:
                    traceback.print_exc()
                    if attempts[path] >= 3:
                        raise
                    pending[path] = job
    print('order complete', CELLS, 'cells per file', flush=True)


if __name__ == '__main__':
    main()
