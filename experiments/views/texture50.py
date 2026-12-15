"""Multiscale marginal surprise, ordinal motifs and rank aggregation. Offline, no labels."""
import numpy as np
from exploration_rules import _rank
KEYS=['t50_'+k for k in ('simes','fisher','mult','stouffer','lorentz','causal_pair','dense','sparse','transition','persistence','condition','dispersion')]
def _motif(x):
    n,c=x.shape
    total=[np.zeros(n) for _ in range(3)]
    for d in (1,2,4,8,16,32):
        start=np.arange(0,n,d)
        count=np.minimum(d,n-start)
        w=len(start)
        if w<3:continue
        maps=np.zeros((3,w))
        for j in range(c):
            v=np.add.reduceat(x[:,j],start,dtype=np.float64)/count
            symbol=np.floor(4*_rank(v)).astype(np.int32)
            key=16*symbol[:-2]+4*symbol[1:-1]+symbol[2:]
            proba=(np.bincount(key,minlength=64)[key]+.5)/(w-2+32)
            # interior center conditional on surrounding states
            side=4*symbol[:-2]+symbol[2:]
            cond=(np.bincount(key,minlength=64)[key]+.5)/(np.bincount(side,minlength=16)[side]+2)
            surprisal=np.pad(-np.log(proba),1,mode='edge')
            maps[0]+=surprisal/c
            maps[1]=np.maximum(maps[1],surprisal)
            maps[2]+=np.pad(-np.log(cond),1,mode='edge')/c
        for a,arr in zip(total,maps):
            a+=np.interp(np.arange(n),start+(count-1)/2,_rank(arr))
    return [_rank(a) for a in total]
def scores(x,z,keys):
    from scipy.special import ndtri
    s=np.logaddexp(0.,z)
    p=np.stack([1.-_rank(v) for v in s])
    a=-np.log(p);f=a.mean(0);b=sum(s)/6.
    t=np.sort(p,axis=0)
    sim=-np.log((6*t/np.arange(1,7)[:,None]).min(axis=0))
    vals=dict(simes=sim,fisher=f+_rank(b),mult=np.sqrt(f*b),
              stouffer=-ndtri(p).mean(0),
              lorentz=np.tan(np.pi*(.5-p)).mean(0),
              causal_pair=np.sqrt(a[1:]*a[:-1]).mean(0),
              persistence=np.median(a,axis=0)+f,dispersion=np.sqrt((a*a).mean(0)))
    if {'t50_dense','t50_sparse','t50_transition','t50_condition'}.intersection(keys):
        den,sp,co=_motif(x)
        vals.update(dense=f-np.log1p(-den),sparse=f-np.log1p(-sp),transition=f-np.log1p(-co),condition=np.sqrt(co*_rank(b)))
    for k in keys:yield k,vals[k[4:]]
def describe(k):
    defs={'simes':'对六个 p 升序排列，输出 −ln min_j(6p_(j)/j)，j 从 1 起算。','fisher':'输出 F+R(B)，保留尾部信息的同时引入有界的原分数排序。','mult':'输出 √(F×B)，使置信度与序列内稀有度同时生效。','stouffer':'输出六条 −Φ⁻¹(p) 的均值，Φ 是标准正态分布函数。','lorentz':'输出 tan[π(0.5−p)] 的六尺度均值。','causal_pair':'输出相邻两尺度 a 几何平均数的五对均值。仅检验邻近分辨率的一致性。','persistence':'输出 F 加六条 a 的中位数。','dispersion':'输出六条 a 的均方根。','dense':'输出 F−ln(1−D)。','sparse':'输出 F−ln(1−S)。','transition':'输出 F−ln(1−C)。','condition':'输出 √(C×R(B))。'}
    key=k[4:]
    extra=''
    if key in ('dense','sparse','transition','condition'):
        extra=('在每个倍率按整段块均值重建输入，共 w 个块，w<3 时跳过。每列取 floor(4R) 得四个符号。连续三个符号作为一个模式，'
               '对出现次数为 m、两端符号组合共出现 l 次的模式，在中心位置计算 −ln[(m+1/2)/(w−2+32)] 和 −ln[(m+1/2)/(l+2)]。'
               '两端复制最近内点。前者的通道均值与最大值以及后者通道均值分别在块轴取 R，再以实际块中心插值、跨尺度相加、沿时间取 R 得到 D、S、C。')
    return '沿全序列取中秩比例 R，p=1−R(Softplus(z_d))，a=−ln p，F 为六条 a 的均值，B 为六尺度原分数。p 是相对次序，相关尺度间的组合只用于排序。'+extra+defs[key]
