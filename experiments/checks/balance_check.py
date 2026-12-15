"""Reconstruct both readouts directly from physical timestamps and scipy average ranks."""
import a100,grade
from base import *
from metric_tiles import volume
from TSB_AD.evaluation.basic_metrics import basic_metricor
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import rankdata
from scipy.special import expit
from fusion_check import _raw,_delta
D=HERE/'fusion51'
def score(z,h):
    # Use stable ties in the exact same order as the audited candidate.
    raw=np.sort(np.logaddexp(0.,z),axis=0)
    v=raw[1:-1].mean(0)
    q=-np.expm1(-raw[1:-1]).mean(0)
    q2=np.sort(expit(z),axis=0)[1:-1].mean(0)
    assert np.max(abs(q-q2))<1e-14
    R=lambda a:(rankdata(a,method='average')-.5)/len(a)
    y=R(h);x=R(q);r=R(v)
    # E[X]^2/E[X^2] is stable using a max-scaled array.
    def contrast(u):
        t=u/(u.max() or 1.)
        return max(0.,1.-float(np.mean(t)**2/max(np.mean(t*t),1e-300)))
    cv,ch=contrast(v),contrast(h)
    w=cv/(cv+ch) if cv+ch>1.e-15 else .5
    b=2/3
    return {'ptrim/level8':np.sqrt(np.sqrt(np.sqrt(b*x**8+(1-b)*y**8))),
            'trim/contrast4':np.sqrt(np.sqrt(w*r**4+(1-w)*y**4))},w
def one(entry):
    r,official=entry
    fn=r['file'];ref=read(D/'balance-scores/eva'/(Path(fn).stem+'.json'))
    assert ref['sign']==read(D/'balance.json')['sign']
    y,w=grade.observed(r)
    assert r['period']==w and fn==ref['file']
    values,ratio=score(_raw(r),_delta(r,'mean'))
    out={}
    for k,z in values.items():
        i,j=k.split('/')
        a=ref['data']['balance'][i][j]
        b=float(volume(basic_metricor(),y,z,w,thre=250)[-1])
        out[k]=dict(expected=a,actual=b,sha=hashlib.sha256(z.tobytes()).hexdigest(),err=abs(a-b))
        if official:out[k]['reference_error']=abs(float(basic_metricor().RangeAUC_volume_opt(y,z,w,thre=250)[-1])-a)
    return dict(file=fn,values=out,adaptive_weight=ratio)
if __name__=='__main__':
    z=read(taskdir('mr',22000)/'summary.json')
    assert len(z['series'])==180 and sha('fusion_balance.py')==read(D/'balance.json')['sha']['fusion_balance.py']
    rows=sorted(z['series'],key=lambda r:(r['n']*(1+r['period']),r['file']))
    with ProcessPoolExecutor(8) as pool:
        results=list(pool.map(one,[(r,i<12)for i,r in enumerate(rows)]))
    summary={}
    for k in results[0]['values']:
        scores=[r['values'][k] for r in results]
        summary[k]=dict(n=len(scores),mean=float(np.mean([v['actual']for v in scores])),max_abs=max(v['err']for v in scores),official_n=sum('reference_error'in v for v in scores),official_max_abs=max(v.get('reference_error',0.)for v in scores))
    print(summary,flush=True)
    assert all(max(v['max_abs'],v['official_max_abs'])<1e-9 for v in summary.values())
    emit(D/'balance-verified.json',dict(summary=summary,rows=results,ok=True))
