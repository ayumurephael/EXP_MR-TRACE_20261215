"""Offline postprocessors of one frozen checkpoint. No labels or file metadata.

Inputs are finite x[T,C] before normalization and aligned logits z[6,T].
Each rule is evaluated identically on every series. The requested rule subset
does not change any rule's definition. The covariance path processes one
resolution at a time, using bounded-size chunks for non-matrix operations.
"""
from __future__ import annotations

import numpy as np
from exploration_rules import SCALES, _rank, _restore


_WEIGHTS = {
    'info': 'I',
    'relative': 'I/H',
    'agreement': 'C',
    'supported': 'C×I/H',
}
_DYNAMIC = ('duration', 'filled', 'bridge', 'context', 'adapt', 'margin')
_STATE = ('joint', 'conditional', 'velocity', 'innovation')
_STRUCT = (*_STATE, 'consensus', 'residual', 'change', 'tail',
           'aligned', 'validated', 'tail_gate')
KEYS = ['a50_' + k for k in ('odds', 'self', *_WEIGHTS, *_DYNAMIC, *_STRUCT)]


def _mean(a, left, right):
    """Mean over inclusive [t-left,t+right], clipped to actual observations."""
    n = len(a)
    t = np.arange(n)
    lo, hi = np.maximum(0, t - left), np.minimum(n, t + right + 1)
    acc = np.r_[0., np.cumsum(a, dtype=np.float64)]
    # Negative round-off is impossible for nondecreasing prefix sums.
    return (acc[hi] - acc[lo]) / (hi - lo)


def _entropy(p):
    q = 1. - p
    return -(p * np.log(np.where(p > 0., p, 1.)) +
             q * np.log(np.where(q > 0., q, 1.)))


def _weights(prob):
    """Descriptive indices of temporal variation and cross-scale support."""
    h = _entropy(prob.mean(axis=1))
    mi = np.maximum(0., h - _entropy(prob).mean(axis=1))
    mi[np.ptp(prob, axis=1) == 0.] = 0.
    ratio = np.divide(mi, h, out=np.zeros_like(mi), where=h > 0.)
    v = np.stack([_rank(a) - .5 for a in prob])
    norm = np.sqrt(np.einsum('ij,ij->i', v, v))
    v /= np.where(norm > 0, norm, 1.)[:, None]
    agreement = np.maximum(0., v @ v.T)
    np.fill_diagonal(agreement, 0.)
    support = agreement.sum(axis=1) / (len(v) - 1)
    return dict(info=mi, relative=ratio, agreement=support,
                supported=support * ratio)


def _pool(a, w):
    return np.einsum('ij,i->j', a, w / w.sum()) if w.sum() > 0 else a.mean(axis=0)


def _duration(p):
    """Half typical excursion length for separated rectangular pulses."""
    tv = np.sum(np.abs(np.diff(p)))
    if tv == 0.:
        return 0
    return min(len(p) - 1, int(np.rint(np.abs(p - np.median(p)).sum() / tv)))


def _dynamic(s, prob, names):
    result = {name: np.zeros(s.shape[1]) for name in names}
    for d, row, p in zip(SCALES, s, prob):
        width = _duration(p)
        if {'duration', 'filled', 'adapt', 'margin'} & names:
            local = _mean(row, width, width)
            if 'duration' in names:
                result['duration'] += local
            if 'filled' in names:
                result['filled'] += np.maximum(row, local)
            if 'adapt' in names:
                # Preserve the sharper of two hypotheses when the width is tiny.
                result['adapt'] += .5 * (row + local)
            if 'margin' in names:
                result['margin'] += np.sqrt(row) * np.sqrt(local)
        if 'bridge' in names:
            # Two-sided support avoids filling an interval from a single edge.
            left, right = _mean(row, width, 0), _mean(row, 0, width)
            result['bridge'] += np.maximum(row, np.minimum(left, right))
        if 'context' in names:
            global_mean = row.mean()
            if global_mean > 0:
                background = _mean(row, 1024*d, 1024*d-1)
                result['context'] += row * (2 / (1 + background / global_mean))
    return {k: v / len(SCALES) for k, v in result.items()}


def _matrix(x, d, delta):
    """Build one robust block matrix at a time, never [T,C,D]."""
    n, c = x.shape
    pos = np.arange(0, n, d)
    lengths = np.minimum(n - pos, d)
    m = len(pos) - int(delta)
    a = np.empty((m, c), dtype=np.float64)
    active = 0
    chunk = max(1, (1 << 18) // n)
    for j in range(0, c, chunk):
        u = np.array(x[:, j:j+chunk].T, dtype=np.float64, copy=True, order='C')
        if d != 1:
            # Subtract a per-column constant before averaging. It cancels when
            # centering and prevents spurious changes in constant short tails.
            u -= u.min(axis=1, keepdims=True)
            u = np.add.reduceat(u, pos, axis=1) / lengths
        if delta:
            u = np.diff(u, axis=1)
        u -= np.median(u, axis=1, keepdims=True)
        mag = np.abs(u)
        scale = np.median(mag, axis=1)
        scale = np.where(scale > 0., scale, mag.mean(axis=1))
        u /= np.where(scale > 0., scale, 1.)[:, None]
        np.arcsinh(u, out=u)
        u -= u.mean(axis=1, keepdims=True)
        rms = np.sqrt(np.einsum('ij,ij->i', u, u) / m)
        keep = rms > 0.
        size = int(keep.sum())
        a[:, active:active+size] = (u[keep] / rms[keep, None]).T
        active += size
    return a[:, :active]


def _precision_features(a):
    """Shrink a standardized covariance, return energy and largest residual."""
    m, c = a.shape
    if c == 0:
        return np.zeros(m), np.zeros(m)
    if c == 1:
        return a[:, 0] ** 2, np.abs(a[:, 0])
    cov = (a.T @ a) / m
    tr = float(np.trace(cov))
    sq = float(np.einsum('ij,ij->', cov, cov))
    den = (m + 1 - 2/c) * (sq - tr*tr/c)
    alpha = min(1., ((1 - 2/c)*sq + tr*tr) / den) if den > 0 else 1.
    cov *= 1 - alpha
    cov.flat[::c+1] += alpha * tr / c
    omega = np.linalg.inv(cov)
    root = np.sqrt(np.diag(omega))
    energy, peak = np.empty(m), np.empty(m)
    chunk = max(1, (1 << 18) // c)
    for i in range(0, m, chunk):
        block = a[i:i+chunk]
        pred = block @ omega
        energy[i:i+chunk] = np.einsum('ij,ij->i', pred, block) / c
        peak[i:i+chunk] = np.max(np.abs(pred / root), axis=1)
    return energy, peak


def _structural(x, s, names):
    n = len(x)
    wanted = set(_STATE) if names.difference(_STATE) else names
    rows = {k: np.zeros(n) for k in wanted}
    aligned = np.zeros(n)
    for d, score in zip(SCALES, s):
        combined = np.zeros(n)
        m = (n + d - 1) // d
        for delta in (False, True):
            fields = _STATE[2:] if delta else _STATE[:2]
            if not wanted.intersection(fields):
                continue
            if m - int(delta) < 2:
                for key in fields:
                    if key in wanted:
                        rows[key] += .5
                combined += 1.
                continue
            feats = _precision_features(_matrix(x, d, delta))
            for key, v in zip(fields, feats):
                if key not in wanted:
                    continue
                u = _rank(v)
                if delta:
                    u = np.r_[.5, u]
                restored = _restore(u, n, d)
                rows[key] += restored
                combined += restored
        if 'aligned' in names:
            aligned += score * (1. + combined / 4.)
    for a in rows.values():
        a /= len(SCALES)
    base = s.mean(axis=0)
    out = {name: base * (1. + rows[name]) for name in names.intersection(_STATE)}
    if not names.difference(_STATE):
        return out
    a = sum(rows[k] for k in _STATE) / 4.
    if 'consensus' in names:
        out['consensus'] = base * (1. + a)
    if 'residual' in names:
        out['residual'] = base * (1. + .5 * (rows['conditional'] + rows['innovation']))
    if 'change' in names:
        out['change'] = base * (1. + .5 * (rows['velocity'] + rows['innovation']))
    if 'tail' in names:
        out['tail'] = -np.log1p(-_rank(base)) - np.log1p(-_rank(a))
    if 'aligned' in names:
        out['aligned'] = aligned / len(SCALES)
    if 'validated' in names:
        w = np.array([max(0., np.mean((_rank(v) - .5) * (a - a.mean()))) for v in s])
        out['validated'] = _pool(s, w)
    if 'tail_gate' in names:
        out['tail_gate'] = base * (1. - np.log1p(-_rank(a)))
    return out


def scores(x, z, keys=None):
    """Yield (key, float64[T]) in caller order. Evaluation is deterministic."""
    x, z = np.asarray(x), np.asarray(z, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 1 or z.shape != (len(SCALES), len(x)):
        raise ValueError('expected x[T,C], z[6,T]')
    if not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError('finite input required')
    keys = KEYS if keys is None else [keys] if isinstance(keys, str) else list(keys)
    if not set(keys) <= set(KEYS):
        raise ValueError('unknown rule')
    names = {k[4:] for k in keys}
    s = np.logaddexp(0., z)
    prob = -np.expm1(-s)
    out = {}
    if 'odds' in names:
        out['odds'] = np.logaddexp.reduce(z, axis=0) - np.log(len(z))
    if 'self' in names:
        total = prob.sum(axis=0)
        out['self'] = np.divide(np.einsum('ij,ij->j', prob, s), total,
                                out=s.mean(axis=0), where=total > 0.)
    if names.intersection(_WEIGHTS):
        weights = _weights(prob)
        for name in names.intersection(_WEIGHTS):
            out[name] = _pool(s, weights[name])
    if names.intersection(_DYNAMIC):
        out.update(_dynamic(s, prob, names.intersection(_DYNAMIC)))
    if names.intersection(_STRUCT):
        out.update(_structural(x, s, names.intersection(_STRUCT)))
    for key in keys:
        v = out[key[4:]]
        if v.shape != (len(x),) or not np.isfinite(v).all():
            raise FloatingPointError(key)
        yield key, v


COMMON = (
    '冻结同一检查点。整段序列按 1、2、4、8、16、32 倍分别求不重叠块均值，尾块按实际长度计。'
    '各视图使用 2048 点窗口、512 点步长和末窗覆盖，沿用基线的逐窗归一化与内部多分辨率分支。'
    '在各网格平均重叠 logit，按实际块中心线性插值到原始时间，端点常值延伸。'
    '对齐结果为 z_d，s_d=ln(1+exp(z_d))，p_d=1−exp(−s_d)，B 为六个 s_d 的均值。'
    'R(v) 为沿时间轴计算的中秩百分位，即严格较小的数量加同值数量的一半，再除以总数。'
    '所有统计均使用本条序列，允许利用未来观测，适用于离线评分。无标签、文件名、预设健康前缀或异常比例输入。'
)
_INFO = (
    '对每个视图单独计算二元熵 h(p)=−p ln p−(1−p) ln(1−p)，0 ln 0 取 0。'
    'H=h(mean_t p_d)，I=max(0,H−mean_t h(p_d))，恒定概率的 I 取零。H 为零时 I/H 取零。'
    'I 反映同一视图在不同时间给出不同概率的程度，I/H 用该视图的边际熵校正。'
    'C 是 R(p_d) 与其余五条 R(p) 的 Pearson 相关系数各自取非负部分后的均值，常量相关记零。'
    '它衡量各时间尺度的排序共识。'
)
_DURATION = (
    '每视图按自身的概率起伏确定半径 r。分子为各点 |p_d−median_t(p_d)| 之和，分母为相邻 p_d 绝对差之和。'
    '两者相除后舍入最近整数，半整数取偶数，上限 T−1，分母为零取 0。'
    '对背景中单个占比低于一半且两侧完整的矩形脉冲，该比值等于持续长度的一半。'
    '记 M 为 s_d 在闭区间 [t−r,t+r] 的算术均值，所有越界窗口都裁到真实时间范围。'
)
_COV = (
    '在每个倍率 d 从原始观测独立构造从第 0 点起的块均值序列和相邻块均值一阶差分序列，保留不足整块的尾部。'
    '这两类矩阵分别按列减去中位数，除以绝对偏差中位数，分母为零则改用绝对偏差均值，再为零则取 1。'
    '逐项取反双曲正弦，按列减均值、除以总体标准差，剔除零方差列，得到 m 行 c 列的 U。'
    '以 A=UᵀU/m，a=tr(A)，b=tr(A²) 计算收缩系数 '
    'λ=min(1,((1−2/c)b+a²)/((m+1−2/c)(b−a²/c)))，分母非正或 c=1 取 1。'
    '计算 Ω=((1−λ)A+λaI/c) 的逆矩阵。该收缩式用于稳定相关通道的求逆，不假设时间点独立。'
    '对每行 u 求联合偏离 uΩuᵀ/c 和最大条件残差 max_j |(uΩ)_j|/√Ω_jj。'
    '前者反映多通道联合偏离，后者突出单通道相对其他通道的异常。'
    '各自在当前块序列上求 R，差分值归入右侧块，首块补 0.5。若可用行少于两行或无有效列，该序列给常量 0.5。'
    '按块中心线性插值并在两端恒值延伸，得到各分辨率的块均值联合偏离 J_d、块均值条件残差 K_d、'
    '差分联合偏离 V_d 和差分条件残差 W_d。J、K、V、W 为各自的跨尺度均值，A₀=(J+K+V+W)/4。'
    'B×(1+u) 表示保留基线并加上同一基线经统计量 u 门控后的贡献。'
)
_END = {
    'odds': '最终取 ln(mean_d exp(z_d))，用 logaddexp 累积避免溢出。它在赔率空间平均，允许单一强响应主导。',
    'self': '在每一时刻取 Σ_d p_d s_d / Σ_d p_d，分母为零回退 B。当前时刻异常概率高的视图拥有更大权重。',
    'duration': '各视图输出 M，最后跨视图取均值。',
    'filled': '各视图输出 max(s_d,M)，保留原有峰值并填充局部低谷，最后跨视图取均值。',
    'adapt': '各视图输出 (s_d+M)/2，给瞬时和区域证据相同权重，最后跨视图取均值。',
    'margin': '各视图输出 √s_d×√M，要求瞬时与区域证据共同支持，最后跨视图取均值。',
    'bridge': '分别取 s_d 在 [t−r,t] 和 [t,t+r] 的均值 L 和 U，输出 max(s_d,min(L,U))，跨视图取均值。双侧共同支持才抬高低谷。',
    'context': '在原始时间上，取 s_d 在 [t−1024d,t+1024d−1] 的均值 G，越界裁到真实范围，覆盖一个模型输入窗口。令 g 为整段 s_d 均值。每视图输出 2s_d/(1+G/g)，g 为零则输出零。六条结果等权平均，缓和持续高背景。',
    'joint': '输出 B×(1+J)。',
    'conditional': '输出 B×(1+K)。',
    'velocity': '输出 B×(1+V)。',
    'innovation': '输出 B×(1+W)。',
    'consensus': '输出 B×(1+A₀)。',
    'residual': '输出 B×(1+(K+W)/2)。',
    'change': '输出 B×(1+(V+W)/2)。',
    'tail': '分别求模型与统计量的上尾稀有度，输出 −ln(1−R(B))−ln(1−R(A₀))。',
    'aligned': '在每个尺度内先求 s_d×(1+(J_d+K_d+V_d+W_d)/4)，再对六条结果取均值，保留分数和统计量的同尺度对应关系。',
    'validated': '逐尺度计算 R(s_d) 与 A₀ 的总体协方差，取非负部分为权重，归一到权重和为一，再对 s_d 加权平均。若权重全零则回退 B。',
    'tail_gate': '输出 B×(1−ln(1−R(A₀)))，强化结构统计量尤其罕见的时刻。'
}


def describe(key):
    """Return a standalone Chinese specification, suitable for HTML escaping."""
    if key not in KEYS:
        raise ValueError(key)
    name = key[4:]
    if name in _WEIGHTS:
        body = _INFO + '全段逐视图权重取 ' + _WEIGHTS[name] + '，归一到和为一，对 s_d 加权平均。权重全零时取 B。'
    elif name in _STRUCT:
        body = _COV + _END[name]
    elif name in _DYNAMIC and name != 'context':
        body = _DURATION + _END[name]
    else:
        body = _END[name]
    return COMMON + '\n\n' + body
