"""Alternate views go through the frozen detector. These functions receive neither labels nor provenance."""
import numpy as np
from exploration_rules import _rank
KINDS=('dispersion','detail','speed')
def block_signal(x,d,kind):
    v=np.asarray(x,dtype=np.float64)
    i=np.arange(0,len(v),d)
    length=np.minimum(len(v)-i,d)
    def mean(z):return np.add.reduceat(z,i,axis=0)/length[:,None]
    if kind=='dispersion':
        mu=mean(v)
        ans=np.sqrt(mean((v-np.repeat(mu,length,axis=0))**2))
    elif kind=='speed':
        ans=mean(abs(np.diff(v,axis=0,prepend=v[:1])))
    elif kind=='detail':
        mid=i+(length+1)//2
        acc=np.concatenate([np.zeros_like(v[:1]),np.cumsum(v,axis=0)])
        left=(acc[mid]-acc[i])/(mid-i)[:,None]
        right=(acc[i+length]-acc[mid])/np.maximum(1,i+length-mid)[:,None]
        ans=np.where(length[:,None]>1,right-left,0.)
    else:raise ValueError(kind)
    return np.ascontiguousarray(ans,np.float32),i+(length-1)*.5
def signal(model,x,kind):
    import torch
    total=np.zeros(len(x),np.float64)
    with torch.inference_mode():
        for d in (2,4,8,16,32):
            v,t=block_signal(x,d,kind)
            pred=model.view(v)
            total+=np.logaddexp(0.,np.interp(np.arange(len(x)),t,pred))
    return total/5.
def blend(a,b,mode):
    if mode=='average':return (a+b)/2
    l,r=_rank(a),_rank(b)
    if mode=='rank':return (l+r)/2
    if mode=='or':return np.maximum(l,r)
    if mode=='both':return np.sqrt(l*r)
    raise ValueError(mode)
def describe(key):
    _,kind,method=key.split('.')
    desc={'dispersion':'各传感器每一块内的总体标准差，度量局部波动状态。','speed':'逐传感器先对原时间轴做绝对一阶差分，首行补零，以差分右端所在块求均值，保留振荡及卡死。','detail':'每块取后半段均值减前半段均值，奇数块前半段多一点，单点返回零，保留带方向的局部突变。'}[kind]
    how={'average':'(A+B)/2','rank':'(R(A)+R(B))/2','or':'max(R(A),R(B))','both':'sqrt(R(A) R(B))'}[method]
    return ('保持基线 B 为六外倍率 Softplus 均值。额外在完整原始观测上从第 0 行按 2、4、8、16、32 分别切不重叠块，最后一块保留全部实际行。把原来的外部块均值替换为'+desc+
            '每种网格独立做 2048/512 切窗并补末窗，短段不补造观测。每个窗逐列减中位数，IQR≥0.001 时除以 max(0.001,IQR/1.349)，否则除以 1，截断到 ±30。输入同一冻结模型，保留全部内部分支。平均重叠 logit，以块首尾实际中点线性插回原时刻，端点恒定延拓，每倍率各取 Softplus 后等权平均为 A。最终输出 '+how+'。R 是沿完整时间轴的中秩百分位，严格较小的数量加相等数量的一半再除以长度。')
