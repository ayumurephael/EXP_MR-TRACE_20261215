"""Pure fusion operators on cached, unlabelled branch outputs. All pooling precedes grading."""
import numpy as np
from exploration_rules import _rank
INNER={'mean':'均值','max':'最大值','rms':'均方根','top2':'前二均值','median':'中位数','lme':'对数均指数','lehmer':'证据加权','geom':'几何均值','logit':'平均 logit','fine':'仅 1×','mid':'仅 8×','slow':'仅 32×','late':'先合重叠窗','evidence':'窗间平均证据'}
OUTER={'mean':'均值','max':'最大值','rms':'均方根','top2':'前二均值','median':'中位数','trim':'双侧截尾','lme':'对数均指数','lehmer':'证据加权','geom':'几何均值','logit':'平均 logit','adj':'相邻几何','prob':'平均概率','rank':'中秩平均','tail':'尾部稀有度','support':'跨尺度共识','balanced':'等强度'}
MODES={'raw':'仅原序列','mix':'原序列改融合，差分固定','delta':'原序列固定，差分改融合','both':'两路同改'}
DIMS=(1,2,4,8,16,32)
def sp(z):return np.logaddexp(0.,z)
def isp(u):return u+np.log(-np.expm1(-u))
def windows(n):
    last=max(0,n-2048)
    pos=list(range(0,last+1,512))
    if pos[-1]!=last:pos.append(last)
    return pos
def merge(a,n):
    pos=windows(n);assert len(pos)==len(a) and min(2048,n)==a.shape[1]
    ans=np.zeros((n,)+a.shape[2:],np.float64)
    hits=np.zeros(n,np.float64)
    for i,w in zip(pos,a):
        ans[i:i+len(w)]+=w;hits[i:i+len(w)]+=1
    return ans/hits.reshape((n,)+(1,)*(a.ndim-2))
def reduce(s,op):
    if op=='mean':return np.mean(s,axis=0)
    if op=='max':return s.max(0)
    if op=='rms':return np.sqrt(np.mean(s*s,axis=0))
    if op=='top2':return np.partition(s,-2,axis=0)[-2:].mean(0)
    if op=='median':return np.median(s,axis=0)
    if op=='trim':return np.sort(s,axis=0)[1:-1].mean(0)
    if op=='lme':return np.logaddexp.reduce(s,axis=0)-np.log(len(s))
    if op=='lehmer':return (s*s).sum(0)/np.maximum(s.sum(0),1e-300)
    if op=='geom':return np.exp(np.log(np.maximum(s,1.e-300)).mean(0))
    raise KeyError(op)
def decode(a,n,key):
    if key=='mean':return merge(a[...,3],n)
    z=a[...,:3]
    if key in ('fine','mid','slow'):return merge(z[...,('fine','mid','slow').index(key)],n)
    if key=='max':return merge(np.max(z,axis=-1),n)
    if key=='late':return isp(sp(merge(z,n)).mean(-1))
    if key=='evidence':return isp(merge(sp(a[...,3].astype(np.float64)),n))
    if key=='logit':return merge(z.mean(axis=-1,dtype=np.float64),n)
    s=sp(np.moveaxis(z.astype(np.float64),-1,0))
    return merge(isp(np.maximum(reduce(s,key),1e-300)),n)
def clock(t,d,kind):
    i=np.arange(0,t,d)
    a=(i+np.minimum(i+d,t)-1)*.5
    return (a[1:]+a[:-1])*.5 if kind=='increment' and len(a)>1 else a
def aligned(bundle,t,kind,key):
    a=[]
    for d in DIMS:
        center=clock(t,d,kind)
        logit=decode(bundle['w'+str(d)],len(center),key)
        a.append(np.interp(np.arange(t),center,logit))
    return np.stack(a)
def pool(z,keys=None):
    s=sp(z);keys=keys or list(OUTER);out={}
    ranks=None
    for key in keys:
        if key=='mean':out[key]=sum(s)/6.
        elif key=='logit':out[key]=sp(z.mean(0))
        elif key=='prob':out[key]=-np.expm1(-s).mean(0)
        elif key=='adj':out[key]=np.sqrt(s[1:]*s[:-1]).mean(0)
        elif key=='balanced':out[key]=(s/np.maximum(s.mean(1,keepdims=True),1.e-300)).mean(0)
        elif key in ('rank','tail','support'):
            if ranks is None:ranks=np.stack([_rank(v) for v in s])
            if key=='rank':out[key]=ranks.mean(0)
            elif key=='tail':out[key]=-np.log1p(-ranks).mean(0)
            else:
                u=ranks-.5
                m=u@u.T
                denom=np.sqrt(m.diagonal())
                c=np.maximum(m/np.maximum(denom[:,None]*denom[None,:],1.e-300),0)
                np.fill_diagonal(c,0)
                h=c.sum(1);out[key]=np.einsum('d,dt->t',h/h.sum(),s) if h.sum()>0 else sum(s)/6.
        else:out[key]=reduce(s,key)
    return out
def pair(a,b):return np.sqrt((_rank(a)**2+_rank(b)**2)/2)
def fingerprint():
    from base import sha
    return {k:sha(k) for k in ('fusion_ops.py','branch_dump.py','neural50.py','exploration_rules.py','vusgrid.py')}
