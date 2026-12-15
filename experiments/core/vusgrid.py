"""TSB-AD VUS-PR on the official 250-position threshold grid, for many rules.

The only shared input is a series of binary labels. Scores are kept separate
for the entire computation. The implementation uses inclusive, clipped ranges
and the same overlap condition as basic_metricor.new_sequence.
"""
from __future__ import annotations
import operator
import numpy as np

_GRID = 250


def _geometry(y, radius):
    edges = np.diff(np.r_[np.int8(0), y.astype(np.int8), np.int8(0)])
    start = np.flatnonzero(edges == 1)
    stop = np.flatnonzero(edges == -1) - 1
    # A normal point's soft label is the sum of the shoulders that cover
    # it, capped at one. Every nonzero summand is >= sqrt(1/2). Hence two
    # overlapping shoulders saturate it, even if BOTH are on the same side.
    q = np.flatnonzero(y == 0)
    before = np.searchsorted(stop, q)
    sentinel = len(y) + radius + 1
    left = np.r_[-sentinel, -sentinel, stop]
    right = np.r_[start, sentinel, sentinel]
    dl = q - left[before+1]
    dr = right[before] - q
    first = np.minimum(dl, dr)
    second = np.minimum(np.maximum(dl, dr),
                        np.minimum(q-left[before], right[before+1]-q))
    use = first <= radius
    q, first, second = q[use], first[use], second[use]
    order = np.argsort(second, kind='stable')
    q, first, second = q[order], first[order], second[order]
    cuts = np.searchsorted(second, np.arange(radius+1), side='right')
    return start, stop, q, first, cuts


def _rows(bins):
    """Rowwise histograms without Python loops over time points."""
    r = len(bins)
    codes = bins + (_GRID*np.arange(r))[:, None]
    return np.bincount(codes.ravel(), minlength=r*_GRID).reshape(r, _GRID)


def _thresholds(values, y):
    r, n = len(values), len(y)
    bins = np.empty((r, n), np.uint8)
    predicted = np.empty((r, _GRID), np.int64)
    original = np.empty_like(predicted)
    pos = np.linspace(0, n-1, _GRID).astype(int)
    for i, v in enumerate(values):
        s = np.asarray(v)
        if s.shape != y.shape or not np.isfinite(s).all():
            raise ValueError('expected a finite score vector matching labels')
        if s.dtype.kind not in 'f':
            s = s.astype(np.float64)
        neg = -s
        thresholds = np.sort(neg)[pos]
        j = np.searchsorted(thresholds, neg, side='left')
        bins[i] = j
        predicted[i] = np.bincount(j, minlength=_GRID).cumsum()
        original[i] = np.bincount(j[y], minlength=_GRID).cumsum()
    return bins, predicted, original


def _batch(y, values, w, geom):
    start, stop, q, first, cuts = geom
    bins, predicted, original = _thresholds(values, y)
    n, r = len(y), len(values)
    positives = int(y.sum())
    # Minimum threshold index per anomalous segment. Odd positions of
    # reduceat describe negative gaps and are discarded.
    boundaries = np.column_stack((start, stop+1)).ravel()
    if boundaries[-1] == n:
        boundaries = boundaries[:-1]
    minimum = np.minimum.reduceat(bins, boundaries, axis=1)[:, ::2].copy()
    radius = w // 2
    # Histograms of the points still having only one active shoulder, indexed
    # by nearest distance, rule and threshold. Saturated points move out once.
    hist = np.empty((radius+1, r, _GRID), dtype=np.float64)
    shift = _GRID * first
    for i in range(r):
        hist[:, i, :] = np.bincount(shift + bins[i, q],
                                    minlength=(radius+1)*_GRID).reshape(-1, _GRID)
    saturated = np.zeros((r, _GRID), dtype=np.float64)
    offsets = np.arange(r)[:, None]
    total = np.zeros(r, dtype=np.float64)
    distance = np.arange(radius+1)
    for h in range(radius+1):
        if h:
            # Growing all intervals by one at each side suffices to update
            # the minima. Merge intervals only when they actually overlap.
            start = np.maximum(0, start-1)
            stop = np.minimum(n-1, stop+1)
            np.minimum(minimum, bins[:, start], out=minimum)
            np.minimum(minimum, bins[:, stop], out=minimum)
            distinct = np.flatnonzero(stop[:-1] < start[1:]) + 1
            if len(distinct) + 1 < len(start):
                groups = np.r_[0, distinct]
                minimum = np.minimum.reduceat(minimum, groups, axis=1)
                start = start[groups]
                stop = stop[np.r_[distinct-1, len(stop)-1]]
            lo, hi = cuts[h-1], cuts[h]
            if hi > lo:
                moved = bins[:, q[lo:hi]]
                saturated += _rows(moved)
                np.add.at(hist, (first[lo:hi], offsets, moved), -1.)

        existence = _rows(minimum).cumsum(axis=1) / len(start)
        # Even and odd widths have identical interval endpoints but different
        # weights. Apply the exact square-root shoulder at each width.
        for width in range(2*h, min(w, 2*h+1)+1):
            if h and cuts[h] < len(q):
                weight = np.sqrt(1. - distance[1:h+1]/width)
                extra = np.einsum('d,dij->ij', weight, hist[1:h+1])
                extra += saturated
            else:
                extra = saturated
            extra = extra.cumsum(axis=1)
            hits = original + extra
            recall = np.minimum(1., hits/(positives + .5*extra)) * existence
            delta = np.diff(recall, axis=1, prepend=0.)
            total += (delta * (hits / predicted)).sum(axis=1)
    return total / (w+1)


def grade_many(ground_truth, scores: dict[str, np.ndarray], w) -> dict[str, float]:
    """Compute one VUS-PR per score vector on a shared binary label series."""
    w = operator.index(w)
    y = np.asarray(ground_truth)
    if w < 0 or y.ndim != 1 or not np.all((y == 0) | (y == 1)):
        raise ValueError('expected a nonnegative width and binary labels')
    y = y.astype(bool, copy=False)
    if not y.any() or y.all():
        raise ValueError('TSB-AD benchmark labels must contain both classes')
    if not scores:
        return {}
    geometry = _geometry(y, w//2)
    names = list(scores)
    # Bound concurrent work for many very long or densely labeled series.
    size = max(1, min(64, (1 << 26) // (5*len(y) + (w//2+1)*_GRID*8)))
    out = {}
    for j in range(0, len(names), size):
        keys = names[j:j+size]
        result = _batch(y, [scores[k] for k in keys], w, geometry)
        out.update(zip(keys, map(float, result)))
    return out
