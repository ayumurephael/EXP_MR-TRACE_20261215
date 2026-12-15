"""Cross-check selected rules with independent ranks and metric tiles, plus the upstream evaluator."""
from pathlib import Path
import hashlib
import numpy as np
from scipy.stats import rankdata
from concurrent.futures import ProcessPoolExecutor

def read_fine(packet,n,increment):
    channels=[]
    for d in (1,2,4,8,16,32):
        t=np.arange(0,n,d)
        t=(t+np.minimum(t+d,n)-1)/2
        if increment and len(t)>1:t=.5*(t[1:]+t[:-1])
        last=max(len(t)-2048,0)
        starts=np.unique(np.r_[np.arange(0,last+1,512),last])
        z=np.zeros(len(t),dtype=float);count=np.zeros(len(t),int)
        buf=packet['w'+str(d)][:,:,0]
        assert len(starts)==len(buf)
        for p,w in zip(starts,buf):
            z[p:p+len(w)]+=w;count[p:p+len(w)]+=1
        assert count.min()>0
        channels.append(np.logaddexp(0.,np.interp(np.arange(n),t,z/count)))
    return np.stack(channels)

def candidates(a,h):
    # The two paths both read exclusively column zero, 1x.
    T=a.shape[1]
    rank=lambda v:(rankdata(v,method='average')-.5)/T
    trim=np.sort(a,axis=0)[1:-1]
    u=rank(np.expm1(np.log1p(trim).mean(0)))
    v=rank(sum(h)/6)
    w=rank(np.sqrt(h[:-1]*h[1:]).mean(0))
    r=2/3
    z=rank(trim.mean(0))
    return {'solo:balanced':(a/np.maximum(a.mean(1,keepdims=True),1.e-300)).mean(0),
            'robust:logtrim:level8':np.sqrt(np.sqrt(np.sqrt(r*u**8+(1-r)*v**8))),
            'joint:trim/adj:l4':np.sqrt(np.sqrt((z**4+w**4)/2)),
            'robust:trim:level8':np.sqrt(np.sqrt(np.sqrt(r*z**8+(1-r)*v**8)))}

def one(job):
    from fusion_eval import loadpack,grade,health,masks
    from base import HERE,read
    from metric_tiles import volume
    from TSB_AD.evaluation.basic_metrics import basic_metricor
    r,upstream=job
    fn=r['file'];out={}
    ref=read(HERE/'fine15/eva'/(Path(fn).stem+'.json'))
    a,h=(read_fine(loadpack('eva',key,r),r['n'],key=='increment')for key in ('raw','increment'))
    pred=candidates(a,h)
    y,w=grade.observed(r)
    assert w==ref['period']
    tie=np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(fn.encode()).digest()[:8],'big'))).permutation(len(y))
    y=y.astype(bool);zones=masks(y)
    for k,s in pred.items():
        target=ref
        for token in k.split(':'):target=target[token]
        value=float(volume(basic_metricor(),y.astype(int),s,w,thre=250)[-1])
        d=abs(value-target)
        rec=dict(score=value,error=d,diag=health(s,y,zones,tie),digest=hashlib.sha256(s.tobytes()).hexdigest())
        assert d<1e-9,(fn,k,d)
        if upstream:
            raw=float(basic_metricor().RangeAUC_volume_opt(y.astype(int),s,w,thre=250)[-1])
            rec['direct_error']=abs(raw-target)
            assert rec['direct_error']<1e-9
        out[k]=rec
    return dict(file=fn,results=out)
if __name__=='__main__':
    from fusion_eval import read,emit,HERE
    rows=sorted(read('tsb/mr/22000/summary.json')['series'],key=lambda r:r['n']*(r['period']+1))
    with ProcessPoolExecutor(10) as pool:
        records=list(pool.map(one,[(r,i<12) for i,r in enumerate(rows)]))
    assert len(records)==180
    stats={k:{'mean':float(np.mean([a['results'][k]['score'] for a in records])),
              'max_error':max(a['results'][k]['error']for a in records),
              'direct_max_error':max(a['results'][k].get('direct_error',0)for a in records),
              'diag':np.sum([a['results'][k]['diag'] for a in records],0).tolist()}for k in records[0]['results']}
    print(stats,flush=True)
    emit(HERE/'fine15/verified.json',dict(n=180,upstream=12,summary=stats,rows=records))
