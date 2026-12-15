"""Independent retrospective input views for one frozen TRACE predictor.

Only raw [time, channel] observations enter the signal generator. No labels,
file identifiers, presumed healthy prefixes or other checkpoints are read.
Each output is one unblended score per original observation. The caller owns
the fixed development-only comparison and fusion with the reference score.
"""
from __future__ import annotations

import numpy as np

import neural_views as legacy
from exploration_rules import _rank


SCALES = (1, 2, 4, 8, 16, 32)
NEW = ("reverse", "halfphase", "increment", "innovation", "orderstat")
KINDS = NEW + tuple(legacy.KINDS)


def _channel_view(x, kind):
    """Global, label-free sensor coordinates. Compute once before blocking."""
    if kind not in ("innovation", "orderstat"):
        return x
    n, c = x.shape
    q = np.empty((n, c), dtype=np.float64)
    for j in range(c):
        u = _rank(x[:, j])
        if kind == "orderstat":
            q[:, j] = -np.log(2.0 * np.minimum(u, 1.0 - u))
        else:
            # Midranks have mean 1/2, including all tied groups.
            z = u - 0.5
            rms = np.sqrt(np.mean(z * z))
            q[:, j] = z / rms if rms > 0 else 0.0
    if kind == "orderstat":
        q.sort(axis=1)
        return q.astype(np.float32)
    # Joint solution of c separate ridge regressions. For channel j,
    # beta_{-j} = -K[-j,j] / K[j,j]. No intercept for centered columns.
    gram = q.T @ q / n
    precision = np.linalg.solve(gram + np.eye(c), np.eye(c))
    projection = precision / np.diag(precision)[None, :]
    return (q @ projection).astype(np.float32)


def _grid(x, d, kind):
    """Return grid values and physical centers. Centers remain chronological."""
    n = len(x)
    if kind == "halfphase":
        start = np.r_[0, np.arange(d // 2, n, d)]
    else:
        start = np.arange(0, n, d)
    stop = np.r_[start[1:], n]
    centers = (start + stop - 1) * 0.5
    if d == 1:
        means = x
    else:
        sums = np.add.reduceat(x, start, axis=0, dtype=np.float64)
        means = (sums / (stop - start)[:, None]).astype(np.float32)
    if kind == "increment":
        if len(means) == 1:
            return np.zeros_like(means), centers
        return np.diff(means, axis=0), 0.5 * (centers[1:] + centers[:-1])
    if kind == "reverse":
        return np.ascontiguousarray(means[::-1]), centers
    return means, centers


def signal(predictor, x, kind):
    """One score on [0,T) from Reader.view. Input and model are unchanged."""
    import torch

    if kind not in KINDS:
        raise ValueError(f"Unknown frozen input transform {kind!r}")
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or min(x.shape) < 1 or not np.all(np.isfinite(x)):
        raise ValueError("Expected nonempty finite [time,channel] input")
    if kind in legacy.KINDS:
        score = legacy.signal(predictor, x, kind)
    else:
        scales = SCALES[1:] if kind == "halfphase" else SCALES
        source = _channel_view(x, kind)
        clock = np.arange(len(x))
        score = np.zeros(len(x), dtype=np.float64)
        with torch.inference_mode():
            for d in scales:
                view, t = _grid(source, d, kind)
                if not np.isfinite(view).all():
                    raise FloatingPointError(f"Nonfinite {kind} input at scale {d}")
                z = np.asarray(predictor.view(view), dtype=np.float64)
                if z.shape != t.shape or not np.all(np.isfinite(z)):
                    raise ValueError(f"Invalid logits for {kind} at scale {d}")
                if kind == "reverse":
                    z = z[::-1]
                score += np.logaddexp(0.0, np.interp(clock, t, z))
        score /= len(scales)
    if score.shape != (len(x),) or not np.all(np.isfinite(score) & (score >= 0)):
        raise FloatingPointError(f"Invalid {kind} score")
    return score


_NOTES = {
    "reverse": (
        "反向读取。对每个倍率先在原时间顺序按块取各列均值，固定每块对应的原始时间范围。"
        "再把整个块序列逆序送入网络。各窗在逆序轴上独立切分与拼接，拼接完将输出 logit 逆序恢复。"
        "该视图探查故障起点和恢复沿的方向偏好。若末窗位置不落在步长网格上，反向也会改变覆盖位置。"
    ),
    "halfphase": (
        "半块相移。每个倍率 d 的边界改为 0、d/2、d/2+d、d/2+2d 等，"
        "只保留小于 T 的边界，最后加 T。逐块逐列取算术均值，首尾均按实际长度求均值和中心。"
        "该视图保留原分块边界两侧的联合信息，用于检查短异常被相邻块分摊的影响。"
    ),
    "increment": (
        "有符号跨块变化。每块逐列取均值 m，中心为 t。网络输入为相邻两块的 m[j]−m[j−1]，"
        "该差分样本定位在 (t[j]+t[j−1])/2，块数减一。若仅有一个块，在该中心放一个零向量。"
        "可保留多个传感器在不同时间跨度上同时上升或反向变化的关系。"
    ),
    "innovation": (
        "秩相关条件残差。每列在完整 T 行上取中秩百分位 q，等于严格较小数加并列数的一半后除以 T。"
        "将 q−0.5 按列除以自身均方根得到 Z，常量列置零。计算 K=(I+ZᵀZ/T)⁻¹，"
        "第 j 列替换为 (ZK)[:,j]/K[j,j]，随后按块取均值。"
        "这等于逐列用其余传感器预测该列后保留残差，岭回归目标为平均平方误差加系数平方和。"
        "相关矩阵仅从当前序列估计。强共振可能被削弱，原本同步的传感器发生脱离时可能更突出。"
    ),
    "orderstat": (
        "尾部强度排序。每列在完整 T 行上取中秩百分位 q，等于严格较小数加并列数的一半后除以 T。"
        "将双侧偏离转为 −ln(2 min(q,1−q))。逐行按强度从小到大排序，保留全部列，再按块取均值。"
        "列索引代表强度次序，传感器身份和偏离方向被舍弃。该视图用于识别异常通道轮换时仍持续存在的系统级偏离。"
    ),
    "dispersion": "块内离散度。逐块逐列计算总体标准差，分母为块内实际样本数。保留波动增强和异常平稳的线索。",
    "detail": (
        "块内有向变化。逐块逐列取后半块均值减前半块均值，奇数长度时前半块多一个点，"
        "单点块置零。用于保留块内发生的阶跃及方向。"
    ),
    "speed": "变化速率。先逐列取相邻原始样本的绝对差，首点记零，再按差分右端的时间归属取块均值。用于区分振荡与停滞。",
}


def describe(kind):
    if kind not in KINDS:
        raise ValueError(kind)
    scales = SCALES[1:] if kind in legacy.KINDS or kind == "halfphase" else SCALES
    blocks = ("完整序列从第 0 点开始按 d 行切不重叠块，尾块保留所有实有行。"
              if kind != "halfphase" else "")
    return (
        "从完整观测序列独立构造倍率 d∈{" + "、".join(map(str, scales)) + "} 的各个网格。"
        + blocks + _NOTES[kind]
        + "每个网格都用同一冻结模型，保留内部多分辨率分支。按 2048 点窗口、512 点步长切分，"
        "必要时追加右对齐末窗，短序列整段输入。窗内逐列减中位数，IQR≥0.001 时除以 max(0.001,IQR/1.349)，"
        "否则除以 1，截断到 ±30。按覆盖数平均重叠 logit。使用各块实际首末点的中点"
        "（跨块差分改用上述差分中心）线性插回原时刻，两端常值延拓。对每倍率的对齐 logit z 计算"
        " Softplus(z)=ln(1+exp(z))，沿倍率等权平均，得到这一输入视图的分数。"
    )
