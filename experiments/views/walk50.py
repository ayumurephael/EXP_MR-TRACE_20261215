"""Model-independent analog retrieval for an offline six-resolution detector.

Every series builds a dictionary from its own unlabeled observations. A query
and its analog must have disjoint three-block supports. No training split,
timestamps, filenames or target anomaly frequencies enter this routine.
"""
from __future__ import annotations

import numpy as np
from exploration_rules import _rank, _restore, SCALES


KEYS = ['walk_' + k for k in ('point', 'path', 'center', 'sides', 'density',
                               'consensus', 'aligned', 'transport', 'contrast',
                               'tail', 'coupled', 'rare')]


def _grid(x, d):
    """Robust block states, keeping only one grid in memory at a time."""
    n, c = x.shape
    pos = np.arange(0, n, d)
    count = np.minimum(n-pos, d)
    states = np.empty((len(pos), c), dtype=np.float64)
    chunk = max(1, (1 << 18) // n)
    for j in range(0, c, chunk):
        u = np.array(x[:, j:j+chunk].T, dtype=np.float64, order='C', copy=True)
        if d > 1:
            u -= u.min(axis=1, keepdims=True)
            u = np.add.reduceat(u, pos, axis=1) / count
        u -= np.median(u, axis=1, keepdims=True)
        mag = np.abs(u)
        scale = np.median(mag, axis=1)
        scale = np.where(scale > 0., scale, mag.mean(axis=1))
        u /= np.where(scale > 0., scale, 1.)[:, None]
        np.arcsinh(u, out=u)
        rms = np.sqrt(np.einsum('ij,ij->i', u, u) / len(pos))
        states[:, j:j+chunk] = (u / np.where(rms > 0., rms, 1.)[:, None]).T
    return states, pos, count


def _landmarks(m):
    """Centers of equal-width temporal strata, plus endpoint coverage."""
    interior = m - 2
    k = int(np.ceil(np.cbrt(interior)))
    # Integer arithmetic makes perfect cubes and both endpoints reproducible.
    if (k-1)**3 >= interior:
        k -= 1
    if k**3 < interior:
        k += 1
    j = 1 + ((2*np.arange(k)+1) * interior) // (2*k)
    return np.unique(np.r_[1, j, m-2])


def _analog(u, signal):
    """Return five raw discrepancies and an analog score for each block.

    For m>=8 at least one endpoint triple is disjoint from any given
    query triple. Only O(m**(1/3)) landmark centers are visited per row.
    """
    m, c = u.shape
    if m < 8:
        raise ValueError('insufficient disjoint neighborhoods')
    anchors = _landmarks(m)
    refs = [np.ascontiguousarray(u[anchors+h].T) for h in (-1, 0, 1)]
    norm = np.einsum('ij,ij->i', u, u)
    tol = np.finfo(np.float64).eps * (8*c) * max(1., float(norm.max()))
    outcomes = np.empty((6, m))
    # Critical memory limit for long traces. Never materialize m x m or m x k.
    size = max(1, (1 << 18) // len(anchors))
    for first in range(1, m-1, size):
        last = min(first+size, m-1)
        valid = np.abs(np.arange(first, last)[:, None] - anchors) >= 3

        def distance(h):
            part = slice(first+h, last+h)
            dist = u[part] @ refs[h+1]
            dist *= -2.
            dist += norm[part, None]
            dist += norm[anchors+h]
            dist[dist <= tol] = 0.
            return dist

        def nearest(cost):
            low = np.min(cost, axis=1, where=valid, initial=np.inf)
            return low, valid & (cost <= low[:, None] + tol)

        def tied_mean(cost, target):
            _, keep = nearest(cost)
            return np.sum(target, axis=1, where=keep) / keep.sum(axis=1)

        before, point, after = (distance(h) for h in (-1, 0, 1))
        outer = before + after
        full = (outer + point) / 3.
        point_min, _ = nearest(point)
        path_min, path_ids = nearest(full)
        center = tied_mean(outer, point)
        sides = .5 * (tied_mean(before, point) + tied_mean(after, point))
        density = 1. - np.sum(1. / (1. + full/c), axis=1, where=valid) / valid.sum(axis=1)
        # Mean over all tied analogs. Do not select a winning series or time.
        vote = np.sum(path_ids * signal[anchors], axis=1) / path_ids.sum(axis=1)
        outcomes[:, first:last] = (point_min, path_min, center, sides, density, vote)
    outcomes[:, 0] = outcomes[:, 1]
    outcomes[:, -1] = outcomes[:, -2]
    return outcomes


def _view(x, d, s):
    n = len(x)
    if (n+d-1)//d < 8:
        return np.full((5, n), .5), s
    states, pos, count = _grid(x, d)
    reduced = np.add.reduceat(s, pos) / count if d > 1 else s
    metrics = _analog(states, reduced)
    block_ranks = np.empty((5, n))
    for j in range(5):
        block_ranks[j] = _restore(_rank(metrics[j]), n, d)
    return block_ranks, _restore(metrics[5], n, d)


def scores(x, z, keys=None):
    """Yield (rule name, score[T]) from observations[T,C] and logits[6,T]."""
    x, z = np.asarray(x), np.asarray(z, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 1 or z.shape != (len(SCALES), len(x)):
        raise ValueError('expected finite x[T,C], z[6,T]')
    if not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError('missing or invalid inputs')
    keys = KEYS if keys is None else ([keys] if isinstance(keys, str) else list(keys))
    if not set(keys) <= set(KEYS):
        raise ValueError('unknown rule')
    if not keys:
        return
    n = len(x)
    s = np.logaddexp(0., z)
    b = s.mean(axis=0)
    stats, support, aligned = np.zeros((5, n)), np.zeros(n), np.zeros(n)
    for d, v in zip(SCALES, s):
        ranks, vote = _view(x, d, v)
        stats += ranks
        support += vote
        aligned += v * (1. + ranks.mean(axis=0))
        del ranks, vote
    stats /= len(s)
    support /= len(s)
    aligned /= len(s)
    a = stats.mean(axis=0)
    tail = -np.log1p(-_rank(a))
    out = {k: b * (1. + u) for k, u in zip(KEYS[:5], stats)}
    out.update(walk_consensus=b*(1.+a), walk_aligned=aligned,
               walk_transport=.5*(b+support),
               walk_contrast=b*(1.+_rank(b-support)),
               walk_tail=-np.log1p(-_rank(b)) + tail)
    if 'walk_rare' in keys or 'walk_coupled' in keys:
        f = sum(-np.log1p(-_rank(row)) for row in s) / len(s)
        out.update(walk_rare=f+tail, walk_coupled=np.sqrt(b)*np.sqrt(f)*(1.+a))
    for k in keys:
        v = out[k]
        if v.shape != (n,) or not np.isfinite(v).all():
            raise FloatingPointError(k)
        yield k, v


COMMON = (
    '固定同一权重。对整条观测按 d=1、2、4、8、16、32 从第零点分别切不重叠块并求均值，尾块保留实际点。'
    '各网格按 2048 点窗、512 点步长及末窗覆盖推理，沿用基线逐窗归一化与内部多分辨率分支。'
    '在每个网格平均重叠 logit，按实际块中心线性插值到原时间，端点常值延拓。记对齐输出为 z_d，'
    's_d=ln(1+exp(z_d))，B 为六个 s_d 的均值。R(v) 为时间中秩百分位，即严格小于当前值的个数加同值个数的一半再除以总数。'
    '下面所有类比检索均用当前完整序列，不读标签、文件名或假定正常的前缀，属于离线推理。'
    '\n\n每个 d 有 m 个块。从观测块均值出发，每列减中位数后除以绝对偏差中位数，分母为零则改用绝对偏差均值，仍为零取 1。'
    '逐元素取反双曲正弦后除以本列均方根，零列保持零，得到块状态 u_i。若 m≥8，选取 k=ceil((m−2)^(1/3))，'
    '将内部的 m−2 个中心等分为 k 个时间区间，各取区间中点对应索引 1+floor((2j+1)(m−2)/(2k))，j 从 0 到 k−1。'
    '再纳入 1 与 m−2 并去重。每个查询中心 i 从 1 到 m−2，只对上述中心中 |i−q|≥3 的 q 检索，确保前中后三个块互不重叠。'
    '这是确定性分层近似检索，不保证找到全序列精确近邻。'
    '\n\n对每个候选 q，记 L、P、U 为查询和候选的前块、中块、后块状态分别对应的欧氏距离平方，D=(L+P+U)/3。'
    '取五项统计量。①最小 P。②最小 D。③在 L+U 最小的候选上平均 P，度量前后状态相近时中间值偏离的程度。'
    '④分别在 L 最小和 U 最小的候选上求 P 的均值，再平均两个方向。⑤用 c 表示通道总数，求 1−mean_q(1/(1+D/c))，表示缺少相似轨迹的程度。'
    '另在 D 最小的候选上平均其中心块内 s_d 的均值，记为类比分数。平方距离不大于 τ 时置零，不超过最小值加 τ 的候选视为并列，'
    'τ=8c×浮点双精度机器精度×max(1,max_i‖u_i‖²)。首尾块复制最近内部结果。'
    '\n\n五项统计量各自沿块轴取 R，再按真实块中心线性插值复原到原时间轴，两端常值延拓。类比分数只插值。'
    '若 m 小于 8，五项均记 0.5，类比分数直接取 s_d。记各项跨尺度平均为 J₁ 至 J₅，五项均值为 A，各尺度的五项均值为 A_d。'
    '类比分数跨尺度均值为 V，E(v)=−ln(1−R(v))，F=mean_d E(s_d)。中秩变换仅用于比较相对稀有度。'
)
_FORMULA = {
    'walk_point': 'B×(1+J₁)，强调缺少远处对应状态的时刻。',
    'walk_path': 'B×(1+J₂)，强调前中后三块整体少见的轨迹。',
    'walk_center': 'B×(1+J₃)，强调给定双侧背景后仍偏离的中间状态。',
    'walk_sides': 'B×(1+J₄)，兼顾前向预测偏差与反向预测偏差。',
    'walk_density': 'B×(1+J₅)，用全部可用类比轨迹的相似度补充单个近邻。',
    'walk_consensus': 'B×(1+A)，即保留原始分数并加入有界的五项统计门控贡献。',
    'walk_aligned': 'mean_d[s_d×(1+A_d)]，先在同一倍率内匹配分数与结构再平均。',
    'walk_transport': '(B+V)/2，让相似的远端轨迹为本地模型分数提供支持，保留一半直接观测证据。',
    'walk_contrast': 'B×(1+R(B−V))，保留基线并强调比相似轨迹更异常的时刻。',
    'walk_tail': 'E(B)+E(A)，等权累加模型与结构证据的经验尾部稀有度。',
    'walk_rare': 'F+E(A)，每个模型尺度先在自身序列内计算尾部稀有度，再与结构证据相加。',
    'walk_coupled': '√B×√F×(1+A)，结合模型绝对强度与各尺度内相对强度，再乘以有界结构门控。'
}


def describe(key):
    """Self-contained, offline, unlabelled inference specification in Chinese."""
    return COMMON + '\n\n最终输出为 ' + _FORMULA[key]
