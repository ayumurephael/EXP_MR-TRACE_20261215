"""Independent outer operators for the two fixed internal-mean readouts.

Run in the same environment as fusion_eval.py. Only fusion51/joint.json and
fusion51/scores/joint/{dev,eva}/*.json are written. Each receipt contains the
full Cartesian product, including the 208 matched controls from stage pair.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from types import FunctionType

for _env_name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_env_name] = '1'

import numpy as np
import fusion_pair as fp
from base import HERE, emit, read, sha
from fusion_ops import OUTER, aligned, pool
from vusgrid import grade_many

WORKERS = 12
STAGE = 'joint'
CELLS = len(OUTER)**2 * len(fp.PAIRS)


def _identity(v):
    return v


# Execute the exact algebra from fusion_pair.combine with precomputed ranks.
# Only this function's private globals use identity. The original module and
# fp.combine stay unchanged and serve as an independent unranked control.
_combine_ranks = FunctionType(fp.combine.__code__,
                              dict(vars(fp), _rank=_identity),
                              name='combine_ranks')


def _check_rank_path():
    a = np.array([3., 4., 4., 6., 2., 9., 3., 2.])
    b = np.array([8., 7., 7., 7., 5., 9., 0., 0.])
    ref = fp.combine(a, b)
    got = _combine_ranks(fp._rank(a), fp._rank(b))
    if set(got) != set(fp.PAIRS) or any(not np.array_equal(got[k], ref[k]) for k in ref):
        raise RuntimeError('pre-ranked fusion diverged from fusion_pair.combine')


def _banks(split, row):
    from fusion_eval import existing, loadpack
    n = row['n']
    z0, baseline, delta0 = existing(split, row)
    # Check both independent dumps, but do not retain their window tensors.
    z = aligned(loadpack(split, 'raw', row), n, 'raw', 'mean')
    np.testing.assert_allclose(z, z0, atol=1e-6, rtol=0.)
    del z
    # Reuse the original grid wherever it is available. Even a tiny numeric
    # difference between GPU batch sizes could otherwise split exact ties.
    raw = pool(z0)
    np.testing.assert_allclose(raw['mean'], baseline, atol=1e-6, rtol=0.)
    del baseline, z0
    left = {k: fp._rank(raw.pop(k)) for k in OUTER}
    delta = pool(aligned(loadpack(split, 'increment', row), n, 'increment', 'mean'))
    np.testing.assert_allclose(delta['mean'], delta0, atol=1e-6, rtol=0.)
    delta['mean'] = delta0
    right = {k: fp._rank(delta.pop(k)) for k in OUTER}
    return left, right


def _grid(left, right, y, width):
    """No cross-file scores or labels enter a rule. No 3328 x T matrix."""
    result = {}
    pending = {}
    # One external pair gives 13 vectors. Bound the vectors in flight to
    # roughly 64 MiB, permitting a single pair for the longest series.
    batch = max(1, min(4, (64 << 20) // (len(y)*8*len(fp.PAIRS))))

    def flush():
        scored = grade_many(y, pending, width)
        for tag, value in scored.items():
            external, op = tag.rsplit('/', 1)
            result[external][op] = value
        pending.clear()

    for i, x in left.items():
        for j, v in right.items():
            external = i + '/' + j
            result[external] = {}
            for rule, score in _combine_ranks(x, v).items():
                pending[external + '/' + rule] = score
            del score
            if len(pending) == batch*len(fp.PAIRS):
                flush()
    if pending:
        flush()
    return result


def _validate(grid):
    if set(grid) != {i+'/'+j for i in OUTER for j in OUTER}:
        raise ValueError('missing outer pair')
    if any(set(v) != set(fp.PAIRS) for v in grid.values()):
        raise ValueError('missing rank pair')
    if any(not (0 <= a <= 1.+1e-9) for v in grid.values() for a in v.values()):
        raise ValueError('invalid VUS-PR')


def _compare(grid, ref, name):
    for i in OUTER:
        for k in fp.PAIRS:
            got, expected = grid[i+'/mean'][k], ref[i][k]
            if not abs(got-expected) < 1e-9:
                raise ArithmeticError((name, i, 'mean', k, got, expected))


def _verify_control(split, row, grid, y, width):
    from fusion_eval import D, existing, output
    p = output('pair', split, row)
    if p.exists():
        ref = read(p)
        if ref['file'] != row['file'] or ref['sign'] != read(D/'added.json')['sign']:
            raise ValueError('mismatched pair control: '+row['file'])
        _compare(grid, ref['data']['pair'], row['file'])
        return
    # Stage pair can still be queued. Reproduce that exact code path without
    # waiting for it and without writing to its receipt directory.
    z0, _, h0 = existing(split, row)
    ref = {k: grade_many(y, fp.combine(v, h0), width) for k, v in pool(z0).items()}
    _compare(grid, ref, row['file'])


def one(job):
    from fusion_eval import grade, output
    split, row, sign = job
    t0 = time.monotonic()
    path = output(STAGE, split, row)
    left, right = _banks(split, row)
    y, width = grade.observed(row)
    grid = _grid(left, right, y, width)
    del left, right
    _validate(grid)
    _verify_control(split, row, grid, y, width)
    name = row['file']
    source = read(HERE/'disjoint.json')[name][2]
    emit(path, dict(file=name, sign=sign, source=source, data={STAGE: grid}))
    print(STAGE, split, name, CELLS, round(time.monotonic()-t0, 2), flush=True)


def _plan():
    from fusion_eval import D, META, stamp
    if (len(OUTER), len(fp.PAIRS), CELLS) != (16, 13, 3328):
        raise ValueError('expected 16 x 16 x 13')
    files = ('fusion_joint.py', 'fusion_pair.py', 'fusion_eval.py', 'fusion_ops.py',
             'vusgrid.py', 'branch_dump.py', 'grade.py', 'base.py', 'dev.json',
             'eva.json', 'disjoint.json')
    spec = dict(parent=stamp(), checkpoint=META['checkpoint'], stage=STAGE, inner='mean',
                outer=OUTER, pairs=fp.PAIRS, cells=CELLS,
                sha={f: sha(HERE/f) for f in files})
    sign = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    plan = D/'joint.json'
    if plan.exists():
        if read(plan)['sign'] != sign:
            raise RuntimeError('joint plan or inputs changed')
    else:
        emit(plan, dict(**spec, sign=sign,
                        time=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    return sign


def main():
    from explore import data_check
    from fusion_eval import cache, output
    data_check()
    _check_rank_path()
    sign = _plan()
    pending = {}
    for split in ('dev', 'eva'):
        for row in sorted(read(HERE/(split+'.json')), key=lambda r: -r['n']):
            path = output(STAGE, split, row)
            if path.exists():
                old = read(path)
                if old['sign'] != sign or old['file'] != row['file']:
                    raise RuntimeError('stale receipt: '+str(path))
                _validate(old['data'][STAGE])
            else:
                pending[path] = (split, row, sign)
    running = {}
    attempts = {}
    with ProcessPoolExecutor(max_workers=WORKERS) as executor:
        while pending or running:
            for path, job in list(pending.items()):
                if len(running) >= WORKERS*2:
                    break
                split, row, _ = job
                if not all(cache(split, k, row).is_file() for k in ('raw', 'increment')):
                    continue
                attempts[path] = attempts.get(path, 0) + 1
                running[executor.submit(one, job)] = (path, job)
                del pending[path]
            if not running:
                time.sleep(5)
                continue
            complete, _ = wait(running, timeout=5, return_when=FIRST_COMPLETED)
            for future in complete:
                path, job = running.pop(future)
                try:
                    future.result()
                except Exception:
                    traceback.print_exc()
                    if attempts[path] >= 3:
                        raise
                    pending[path] = job
    print('joint complete', CELLS, 'cells per file', flush=True)


if __name__ == '__main__':
    main()
