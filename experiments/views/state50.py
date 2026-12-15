"""Offline dyadic context and localized cross-channel dynamics. No benchmark metadata."""
import numpy as np
from exploration_rules import _rank, _restore, SCALES
from advanced50 import _matrix, _precision_features
KEYS=['state_'+k for k in ('surprise','smooth','pair','fill','relative','vote','condition','edge','inertia','concord','transfer','motion','self')]
def _support(v):
    n=len(v);t=np.arange(n);acc=np.r_[0.,np.cumsum(v)]
    within=np.zeros(n);contrast=np.zeros(n);width=1;cnt=0
    while width<=max(1,n//2):
        def mean(k):
            i=np.maximum(t-k,0);j=np.minimum(t+k+1,n)
            return (acc[j]-acc[i])/(j-i)
        core=mean(width);halo=mean(2*width)
        within+=_rank(core)
        contrast+=_rank(core-halo)
        cnt+=1;width*=2
    return within/cnt,contrast/cnt
def _blocks(x):
    n=len(x)
    step=[]
    for d in SCALES:
        if (n+d-1)//d<4:
            step.append((np.full(n,.5),np.full(n,.5)));continue
        u=_matrix(x,d,False)
        # one step joint covariance, predict center given its immediate neighbors
        m,c=u.shape
        if c==0:
            step.append((np.full(n,.5),np.full(n,.5)));continue
        v=np.hstack((u[1:-1],u[:-2],u[2:]))
        cov=(v.T@v)/len(v)
        # Tikhonov shrinkage 1/SNR with dimension/sample aspect ratio
        K=np.linalg.inv(cov+np.sqrt(3*c/(m-2))*np.eye(3*c))
        a=v@K[:,:c]/np.sqrt(K.diagonal()[:c])
        edge=np.max(np.abs(a),axis=1)
        bulk=np.mean(a*a,axis=1)
        step.append(tuple(_restore(np.pad(_rank(w),1,mode='edge'),n,d) for w in (edge,bulk)))
    return np.array(step)
def scores(x,z,keys):
    n=len(x);s=np.logaddexp(0.,z)
    b=sum(s)/len(s)
    p=np.stack([_rank(v) for v in s])
    v=-np.log1p(-p)
    data={}
    if any(k in keys for k in KEYS[:6]):
        w=[];h=[]
        for a,d in zip(s,SCALES):
            ix=np.arange(0,n,d);end=np.minimum(n,ix+d)
            view=np.add.reduceat(a,ix)/(end-ix)
            l,r=_support(view)
            w.append(_restore(l,n,d));h.append(_restore(r,n,d))
        w=np.stack(w);h=np.stack(h)
        data.update(surprise=(s*(1+h)).mean(0),smooth=(s*(1+w)).mean(0),
            pair=(s*(1+w*h)).mean(0),fill=b*(1+w.mean(0)),
            relative=b*(1+h.mean(0)),vote=(s*(1+w+h)).mean(0))
    if any(k in keys for k in KEYS[6:]):
        a=_blocks(x);edge=a[:,0];bulk=a[:,1];u=(edge+bulk)*.5
        dev=(p-.5)
        align=np.maximum(np.mean(dev*(u-.5),axis=1),0)
        weights=align/align.sum() if align.sum()>0 else np.ones(6)/6
        data.update(condition=b*(1+bulk.mean(0)),edge=b*(1+edge.mean(0)),
            inertia=(s*(1+u)).mean(0),concord=b*(1+(weights@u)),
            transfer=b*(1+u.max(0)),motion=b*(1+np.sqrt(bulk*edge).mean(0)),
            self=(s*(1+u*p)).mean(0))
    for key in keys:yield key,data[key[6:]]
def describe(key):
    k=key[6:]
    intro='B 是六个外倍率的 Softplus 分数 s_d 的均值，R 是沿当前时间轴取中秩比例，p_d=R(s_d)。E 代表六个倍率的等权均值。'
    if key in KEYS[:6]:
        text=('每个倍率把已对齐的 s_d 在原时间轴从 0 起每 d 点取块均值，使用真实尾块，记块数为 m。在块网格上依次取半径 1、2、4、… 至不超过 max(1,⌊m/2⌋)。'
              '以当前块为中心，左右各取半径 r 个块并包含本块，边界截至实际范围，得均值 M_r。对各半径的 R(M_r) 等权平均得 w，对 R(M_r−M_2r) 等权平均得 h。'
              '将 w、h 以真实块中心线性还原，端点常值延伸。')
    else:
        text=('在每个倍率的 m 行块均值矩阵上按列减中位数，除以绝对偏差中位数，为零改用绝对偏差均值，仍为零则用 1。'
              '逐项取 asinh 后按列减均值除总体标准差，移除常量列，剩 c 列。以当前行、前一行、后一行依次横拼成 V，丢弃首尾。'
              '令 K=(VᵀV/(m−2)+√(3c/(m−2))I)⁻¹。每行取 VK 的前 c 列并逐列除以对应的 √K_jj，衡量给定相邻时刻及其他通道时当前值的异常偏离。'
              '对各行最大绝对值、各行平方均值分别取时间中秩，首尾复制相邻值，再按块中心插回且端点外恒值，分别记 e 与 q。若 m<4 或 c=0，二者均设为 0.5。'
              '记 u=(e+q)/2，α_d 为 max(0,mean_t((p_d−0.5)(u_d−0.5))) 除以其六尺度总和，总和为零则取等权。')
    form=['E[s(1+h)]','E[s(1+w)]','E[s(1+wh)]','B(1+E[w])','B(1+E[h])','E[s(1+w+h)]','B(1+E[q])','B(1+E[e])','E[s(1+u)]','B(1+Σα_d u_d)','B(1+max_d u_d)','B(1+E[√(eq)])','E[s(1+up)]'][KEYS.index(key)]
    return intro+text+'返回 '+form+'。'
