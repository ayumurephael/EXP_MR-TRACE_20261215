"""Fixed, symmetric rank fusions of scores from two aligned external views."""
from __future__ import annotations
import numpy as np


PAIRS = {
    'rms': '均方根（原规则）',
    'mean': '算术均值（L1）',
    'geom': '几何均值（G）',
    'l4': '四次幂均值（L4）',
    'min': '较弱分支',
    'max': '较强分支',
    'harmonic': '调和均值',
    'lehmer': '按自身秩加权',
    'tail': '上尾稀有度均值',
    'odds': '几何平均赔率',
    'simes': '双路上尾次序统计',
    'cauchy': '柯西变换均值',
    'contrasts': '算术和几何共识',
}


def _rank(a):
    """Same tie convention as exploration_rules._rank, with no imports."""
    order = np.argsort(a, kind='stable')
    v = a[order]
    n = len(v)
    bounds = np.r_[0, np.flatnonzero(v[1:] != v[:-1])+1, n]
    r = np.empty(n, dtype=np.float64)
    r[order] = np.repeat((bounds[:-1]+bounds[1:])/(2.*n), np.diff(bounds))
    return r


def combine(a, b):
    """Combine raw branch scores, returning one nonnegative array per rule."""
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 1 or a.shape != b.shape or not a.size:
        raise ValueError('expected two nonempty aligned score vectors')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('nonfinite input score')
    x, y = _rank(a), _rank(b)
    square = x**2 + y**2
    m = (x+y)/2.
    g = np.sqrt(x*y)
    lo, hi = np.minimum(x,y), np.maximum(x,y)
    # Ranks are strictly inside (0,1), including the maximum and any ties.
    tangent = (np.tan(np.pi*(x-.5)) + np.tan(np.pi*(y-.5)))/2.
    result = {
        'rms': np.sqrt(square/2.),
        'mean': m,
        'geom': g,
        'l4': np.sqrt(np.sqrt((x**4+y**4)/2.)),
        'min': lo,
        'max': hi,
        'harmonic': 2.*x*y/(x+y),
        'lehmer': square/(x+y),
        'tail': -.5*(np.log1p(-x)+np.log1p(-y)),
        'odds': g/(g+np.sqrt((1.-x)*(1.-y))),
        'simes': -np.log(np.minimum(2.*(1.-hi), 1.-lo)),
        'cauchy': .5+np.arctan(tangent)/np.pi,
        'contrasts': .5*(m+g),
    }
    return result


_SHARED = (
    '在同一条完整离线序列上，取原始观测分支完成外部尺度融合后的逐点分数 a，以及固定增量分支逐点分数 b。'
    '两路必须对应同一时间轴。分别沿时间计算中秩百分位 x=R(a)、y=R(b)。'
    'R(v) 等于严格小于当前值的点数加上等于当前值的点数的一半，再除以序列长度。'
    '并列值同秩，常值分支的秩为 0.5，任一百分位均严格介于 0 和 1 之间。'
    '下列运算逐点进行，输出越大表示越异常。上尾量和赔率仅用于排序，两路可能相关，不将输出解释为显著性或真实异常概率。'
)
_DETAILS = {
    'rms': '输出 √((x²+y²)/2)。沿用原规则，较强响应比在线性均值中贡献更大。',
    'mean': '输出 (x+y)/2。保留两路相同的边际贡献。',
    'geom': '输出 √(xy)。相同算术均值下，两路越一致结果越高。',
    'l4': '输出 ((x⁴+y⁴)/2)^(1/4)。比均方根更偏重较强响应，仍保留另一条分支的贡献。',
    'min': '输出 min(x,y)。要求两路同时提供较强证据。',
    'max': '输出 max(x,y)。保留任一路的高响应，可能放大孤立误报。',
    'harmonic': '输出 2xy/(x+y)。相较几何均值，它对弱分支的约束更强。',
    'lehmer': '输出 (x²+y²)/(x+y)。两路自身百分位作为权重，较强分支得到更多权重。',
    'tail': '输出 −[ln(1−x)+ln(1−y)]/2。先把经验上尾占比转换为稀有度，再取均值。',
    'odds': '输出 √(xy)/(√(xy)+√((1−x)(1−y)))。等价于取两路百分位对应赔率的几何均值后还原到单位区间。',
    'simes': '令 p=min(1−x,1−y)，q=max(1−x,1−y)，输出 −ln(min(2p,q))。单路极高响应和双路共同高响应均可贡献。',
    'cauchy': '令 Z=[tan(π(x−0.5))+tan(π(y−0.5))]/2，输出 0.5+arctan(Z)/π。该变换突出两端的极值，并允许相反信号抵消。',
    'contrasts': '输出 [(x+y)/2+√(xy)]/2。等价于先对平方根取算术均值再平方，强调两路一致性，同时保留单路响应。',
}


def describe(key):
    return _SHARED + '\n\n' + _DETAILS[key]
