"""Unsupervised calibration of aligned internal readouts at ONE outer view.

Input rows are internal 1x, 8x, 32x logits, in that order. There is no
assumption that coarse offsets equal a particular negative value. Any external
scale aggregation happens *after* calibrate() returns. NumPy is sufficient.
"""
from __future__ import annotations

import numpy as np


KEYS = {
    'bn_mean': '时间均值对齐',
    'bn_median': '时间中位数对齐',
    'bn_mad': '稳健位置和幅度对齐',
    'bn_rank': '分支内时间中秩平均',
    'bn_tail': '分支内经验上尾证据',
    'bn_quantile': '向主分支分位数映射',
    'bn_support': '保留主分支的相对排序门控',
    'bn_reliable': '正相关与秩分辨率联合门控',
    'bn_amplitude': '稳健幅度门控与主分支保底',
    'bn_rescue': '双粗分支一致时补回弱响应',
}


def _rank_and_order(v):
    """Twice the zero-based tied midpoint, plus a sorted copy of v."""
    n = len(v)
    order = np.argsort(v, kind='stable')
    sorted_v = v[order]
    bounds = np.r_[0, np.flatnonzero(sorted_v[1:] != sorted_v[:-1])+1, n]
    twice = np.empty(n, dtype=np.int64)
    twice[order] = np.repeat(bounds[:-1] + bounds[1:] - 1, np.diff(bounds))
    return twice, sorted_v


def _scale(row, median):
    distance = np.abs(row - median)
    h = float(np.median(distance))
    return h if h > 0. else float(distance.mean())


def calibrate(z):
    """Return ten nonnegative float64 score vectors keyed by KEYS."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] != 3 or z.shape[1] == 0:
        raise ValueError('expected aligned [3,T] logits in order 1,8,32')
    if not np.isfinite(z).all():
        raise ValueError('all three internal logits must be finite')
    n = z.shape[1]
    main = z[0]
    base = np.logaddexp(0., main)
    # A flat readout carries no ordering evidence. Do not calibrate it into
    # an artificial foreground. Preserve a flat main branch as the anchor.
    active = [j for j in (1, 2) if np.ptp(z[j]) > 0.]
    idx0, ordered = _rank_and_order(main)
    r0 = (idx0 + 1.) / (2.*n)
    sorted_score = np.logaddexp(0., ordered)
    center = r0 - .5
    norm0 = np.sqrt(np.sum(center*center))
    mean0, median0 = main.mean(), np.median(main)
    h0 = _scale(main, median0)
    rank_sum = r0.copy()
    tail_sum = -np.log1p(-r0)
    shift_mean = base.copy()
    shift_median = base.copy()
    robust = base.copy()
    transported = base.copy()
    reliab = 2.*base
    gain = 2.*base
    wr, wg = 2., 2.
    excess = []
    for j in active:
        row = z[j]
        midpoint, _ = _rank_and_order(row)
        rank = (midpoint + 1.) / (2.*n)
        rank_sum += rank
        tail_sum -= np.log1p(-rank)
        mid = np.median(row)
        h = _scale(row, mid)
        shift_mean += np.logaddexp(0., (row-row.mean())+mean0)
        shift_median += np.logaddexp(0., (row-mid)+median0)
        if h0 > 0 and h > 0:
            # Preserve the empirical logit range when a nearly flat auxiliary
            # branch has a handful of extreme outliers.
            with np.errstate(over='ignore'):
                v = np.clip(((row-mid)/h)*h0 + median0, ordered[0], ordered[-1])
            mapped = np.logaddexp(0., v)
        else:
            mapped = np.logaddexp(0., (row-mid)+median0)
        robust += mapped
        # The tied midpoint on an equally spaced grid is an integer or a half.
        # Integer indexing avoids interpolation noise on exact ties.
        q = .5*sorted_score[midpoint//2] + .5*sorted_score[(midpoint+1)//2]
        transported += q
        excess.append(np.maximum(q-base, 0.))
        dev = rank - .5
        norm = np.sqrt(np.sum(dev*dev))
        if norm > 0 and norm0 > 0:
            rho = np.clip(np.sum(dev*center) / (norm * norm0), 0., 1.)
            resolution = min(1., norm / np.sqrt((n*n - 1.) / (12.*n)))
            g = rho*resolution
            reliab += g*q
            wr += g
        weight = h / (h+h0) if h > 0 else 0.
        gain += weight*mapped
        wg += weight
    denom = 1 + len(active)
    if active:
        support = base * (.5 + (rank_sum - r0)/len(active))
    else:
        support = base.copy()
    rescue = base.copy()
    if len(excess) == 2:
        rescue += (1.-r0)*np.sqrt(excess[0])*np.sqrt(excess[1])
    out = dict(bn_mean=shift_mean/denom, bn_median=shift_median/denom,
               bn_mad=robust/denom, bn_rank=rank_sum/denom, bn_tail=tail_sum/denom,
               bn_quantile=transported/denom, bn_support=support,
               bn_reliable=reliab/wr, bn_amplitude=gain/wg, bn_rescue=rescue)
    if any(v.shape != (n,) or not np.isfinite(v).all() or v.min() < 0 for v in out.values()):
        raise FloatingPointError('invalid calibrated score')
    return out


_LEAD = (
    '每个外部倍率单独处理。输入为同一冻结模型内部 1、8、32 倍分支的三条 logit，已按各自有效网格平均重叠窗口并按时间插值至共同的 T 个位置。'
    '记主分支为 z₀，另外两条为 zⱼ。逐条使用整段时间上的统计量，不跨外部倍率或传感器混排，不读文件名、标签或预设健康前缀。'
    '只保留极差大于零的粗分支，记其集合为 J。主分支即使恒定也保留。令 s(v)=ln(1+exp(v))，B=s(z₀)。'
    '本规则给出当前外部倍率的非负逐点分数，跨外部倍率的组合另行执行。'
)
_RANK = (
    '对各分支独立计算时间中秩 rⱼ(t)，严格小于 zⱼ(t) 的点数加相等点数的一半，再除以 T。相等值同秩，常值为 0.5。'
)
_MAD = (
    '对每条 logit 取中位数 mⱼ 和绝对偏差中位数 hⱼ。若 hⱼ 为零，用绝对偏差的算术均值替代。'
    '若 h₀ 和 hⱼ 均为正，将 zⱼ 映为 m₀+h₀(zⱼ−mⱼ)/hⱼ，再截到主分支 logit 的实际最小值与最大值之间，最后求 s 得 Mⱼ。'
    '若任一尺度为零，则 Mⱼ=s(zⱼ−mⱼ+m₀)。'
)
_QUANT = (
    '将 B 升序排列，第 i 项坐标为 (i−0.5)/T，i 从 1 到 T。以 rⱼ 为查询坐标对这条排序曲线做线性插值得 Qⱼ。'
    '粗分支的绝对偏移和单位被消除，时间排序保留。'
)
_DETAIL = {
    'bn_mean': '记 μⱼ 为各分支 logit 的时间均值。输出 [B+Σⱼ∈J s(zⱼ−μⱼ+μ₀)]/(1+|J|)。只移动中心，不改变分支内的 logit 差值。',
    'bn_median': '记 mⱼ 为各分支 logit 的时间中位数。输出 [B+Σⱼ∈J s(zⱼ−mⱼ+m₀)]/(1+|J|)。极少数尖峰对中心的影响受到限制。',
    'bn_mad': _MAD + '输出 (B+Σⱼ∈J Mⱼ)/(1+|J|)。',
    'bn_rank': _RANK + '输出 (r₀+Σⱼ∈J rⱼ)/(1+|J|)。各分支以自身相对次序等权投票。',
    'bn_tail': _RANK + '令 eⱼ=−ln(1−rⱼ)。输出 (e₀+Σⱼ∈J eⱼ)/(1+|J|)。较罕见的高响应贡献更大，该经验稀有度不代表校准后的异常概率。',
    'bn_quantile': _RANK + _QUANT + '输出 (B+Σⱼ∈J Qⱼ)/(1+|J|)。',
    'bn_support': _RANK + '输出 B×(0.5+meanⱼ∈J rⱼ)。当 J 为空时直接输出 B。乘数在 0.5 与 1.5 之间，以中秩 0.5 为中性值。',
    'bn_reliable': _RANK + _QUANT + (
        '令 vⱼ=rⱼ−0.5，lⱼ 为 vⱼ 的欧氏长度。ρⱼ 为 vⱼ 与 v₀ 的余弦相似度截到 [0,1]，任一长度为零时取零。'
        '完全无并列时中秩中心化长度为 L=√((T²−1)/(12T))。设置 gⱼ=ρⱼ×min(1,lⱼ/L)，L 为零时取零。'
        '输出 (2B+Σⱼ∈J gⱼQⱼ)/(2+Σⱼ∈J gⱼ)。主分支的权重至少为一半，排序反向或并列过多的粗分支会被削弱。'
    ),
    'bn_amplitude': _MAD + (
        '定义 gⱼ=hⱼ/(hⱼ+h₀)，分母为零取零。输出 (2B+Σⱼ∈J gⱼMⱼ)/(2+Σⱼ∈J gⱼ)。'
        '按校准前的相对幅度控制贡献，防止微小波动被直接放大到主分支的幅度。主分支权重至少为一半。'
    ),
    'bn_rescue': _RANK + _QUANT + (
        '两个粗分支均有效时令 Eⱼ=max(0,Qⱼ−B)，输出 B+(1−r₀)√(E₁E₂)，否则返回 B。'
        '仅在两个粗分支均给出高于主分支的证据时抬分，主分支自身排序越高，补充量越小。'
    ),
}


def describe(key):
    return _LEAD + '\n\n' + _DETAIL[key]
