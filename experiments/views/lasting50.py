"""Duration-sensitive calibration using no label at inference. Test all chosen rules globally."""
import numpy as np
from scipy.ndimage import minimum_filter1d,maximum_filter1d
from exploration_rules import _rank,SCALES
def retention(x):
    # Flat morphological openings. Odd windows avoid half-sample origin shifts.
    n=len(x);w=1;cnt=0
    out=np.zeros(n)
    while w<=n:
        out+=maximum_filter1d(minimum_filter1d(x,w,mode='nearest'),w,mode='nearest')
        cnt+=1;w=2*w+1
    return out/cnt
def normalize(h):
    total=h.sum()
    return h/total if total>0 else np.ones(len(h))/len(h)
def scores(z):
    s=np.logaddexp(0.,z);n=len(z[0])
    b=sum(s)/6.
    o=retention(b)
    c=np.stack([retention(u) for u in s])
    w=np.stack([(q-np.median(q)).clip(min=0) for q in s])
    stable=np.stack([retention(q) for q in w])
    area=normalize(stable.sum(1)/np.where(w.sum(1)>0,w.sum(1),1.))
    order=np.stack([_rank(q)-.5 for q in s])
    consistency=np.maximum(order@order.T/n,0.)
    np.fill_diagonal(consistency,0)
    rel=normalize(area*consistency.sum(1))
    mass=normalize((stable**2).sum(1)/np.where((w**2).sum(1)>0,(w**2).sum(1),1.))
    rmean=c.mean(0)
    ratios=np.divide(stable,w,out=np.zeros_like(stable),where=w>0)
    result=dict(open_mean=rmean,open_late=o,open_bridge=np.sqrt(b*o),open_keep=b+rmean,
        open_scale=(c*s).mean(0),open_joint=np.sqrt(b*rmean),
        cred_balance=area@s,cred_energy=mass@s,cred_trust=rel@s,cred_joint=rel@c,
        cred_current=(s*(1+ratios)).mean(0),cred_jointpeak=rel@(s+stable),
        cred_restore=b+area@stable,cred_mass=(s*stable).mean(0))
    # All coarse scales enter the recurrence. No matching period supplied.
    products=np.sqrt(c[1:]*c[:-1])
    a=products.mean(0)
    result.update(pair_min=np.minimum(c[1:],c[:-1]).mean(0),pair_hybrid=b+a,
        pair_both=np.sqrt(b*a),pair_weight=normalize(np.sqrt(rel[1:]*rel[:-1]))@products,
        pair_persist=a,pair_dual=np.sqrt((area@s)*a))
    return result
OPS={
'open_mean':'mean(C)','open_late':'O(B)','open_bridge':'√(B·O(B))','open_keep':'B+mean(C)','open_scale':'mean(C·s)','open_joint':'√(B·mean(C))',
'cred_balance':'αᵀs','cred_energy':'βᵀs','cred_trust':'γᵀs','cred_joint':'γᵀC','cred_current':'mean[s·(1+P/W)]，W=0 时比值取 0','cred_jointpeak':'γᵀ(s+P)','cred_restore':'B+αᵀP','cred_mass':'mean(s·P)',
'pair_min':'mean(min(C_d,C_2d))','pair_hybrid':'B+A','pair_both':'√(B·A)','pair_weight':'按 √(γ_d γ_2d) 加权平均各相邻对的几何均值，权重和为零时等权','pair_persist':'A','pair_dual':'√((αᵀs)·A)'}
def describe(key):
    return ('六个外部尺度 Softplus 分数记为 s，先还原到原时间轴，B=mean(s)。对任一曲线 x，以宽度 1、3、7、15、…、2^j−1 逐步扩大至不超过序列长度。'
            '每个宽度先做居中滑动最小值，再做同宽居中滑动最大值，越界均复制端点。把各宽结果等权平均记为 O(x)。它让能持续多个窗口的抬升保留更多分量，原采样宽度 1 也始终参与。'
            '定义 C_d=O(s_d)，W_d=max(s_d−median_t(s_d),0)，P_d=O(W_d)。每尺度计算 ΣP/ΣW 和 ΣP²/ΣW²，总和沿时间，分母为零取 0，再分别跨尺度归一化成 α 与 β。'
            '各尺度的分数先沿时间取中秩 R，再减 0.5。计算与每个其他尺度的乘积时间均值，负值置零后求和，乘以本尺度 α，六项归一为 γ。以上归一化均除总和，全零用等权。'
            '相邻两倍率的 C 逐点取几何平均，再沿五对取均值得 A。最终输出 '+OPS[key]+'。')
