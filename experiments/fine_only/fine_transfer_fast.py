"""Counterfactual readout using the fine logit alone. The ATF backbone remains unchanged."""
import numpy as np
from fusion_ops import DIMS,sp,isp,windows,merge,clock,pool
import fusion_pair as fp
import fusion_balance as fb

def views(bundle,n,view):
    """Columns are native mixed, raw fine and two one-head matched controls."""
    stack=[];err=0.;omitted=0.;total=0.
    for d in DIMS:
        a=bundle['w'+str(d)]
        z=a[...,0].astype(float)
        t=clock(n,d,view)
        s=sp(z)
        # The true single-output control preserves the denominator used in training.
        f=isp(s/3.)
        omitted+=sp(a[...,1:3].astype(float)).sum()
        total+=s.sum()
        u=merge(np.stack((a[...,3],z,f),axis=-1),len(t))
        aligned=np.stack([np.interp(np.arange(n),t,q) for q in u.T])
        original,direct,matched=aligned
        late=isp(sp(direct)/3.)
        err=max(err,float(np.max(np.abs(original-matched))))
        stack.append([original,direct,matched,late])
    return np.array(stack).transpose(1,0,2),dict(max_logit_error=err,coarse_mass=float(omitted/(omitted+total)))

def modes(level,delta):
    a=pool(level,['mean','balanced','prob','trim'])
    b=pool(delta,['mean'])['mean']
    asc=np.sort(sp(level),0)
    q=-np.expm1(-asc[1:-1]).mean(0)
    return {'mean':a['mean'],'balanced':a['balanced'],'prob':a['prob'],'trim':a['trim'],
            'rms':fp.combine(a['mean'],b)['rms'],'ptrim8':fb.blends(q,b)['level8'],
            'adaptive4':fb.blends(a['trim'],b)['contrast4']}

def one(job):
    import hashlib
    from base import read,emit,HERE,sha
    from pathlib import Path
    from fusion_eval import grade,health,masks,loadpack
    from vusgrid import grade_many
    from TSB_AD.evaluation.basic_metrics import basic_metricor
    split,r=job
    fn=r['file'];stem=Path(fn).stem
    x,dx=views(loadpack(split,'raw',r),r['n'],'raw')
    h,dh=views(loadpack(split,'increment',r),r['n'],'increment')
    y,w=grade.observed(r);y=y.astype(bool)
    ok=masks(y)
    tie=np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(fn.encode()).digest()[:8],'big'))).permutation(len(y))
    scores={};stats={}
    for k,z,d in zip(('native','fine','matched','late'),x,h):
        preds=modes(z,d)
        scores[k]=grade_many(y,preds,w)
        stats[k]={a:health(s,y,ok,tie)for a,s in preds.items()}
    ref=read(HERE/'fusion51/scores/raw'/split/(stem+'.json'))
    bal=read(HERE/'fusion51/balance-scores'/split/(stem+'.json'))
    for key in ('mean','balanced','prob','trim'):
        for group,m in [('native','mean'),('fine','fine')]:
            assert abs(scores[group][key]-ref['data']['raw'][m][key])<1e-9
    for key,a,b in [('ptrim8','ptrim','level8'),('adaptive4','trim','contrast4')]:
        assert abs(scores['native'][key]-bal['data']['balance'][a][b])<1.e-9
    out=dict(file=fn,source=ref['source'],counts=ref['counts'],scores=scores,diag=stats,raw=dx,increment=dh,
             checkpoint=read('fusion51/plan.json')['checkpoint'],sha=sha(__file__))
    direct=HERE/'fine15'/('replay-'+split)/(stem+'.json')
    if direct.exists():
        q=read(direct)
        assert max(abs(scores[k][a]-q['scores'][k][a])for k in scores for a in scores[k])<1e-9
        assert stats==q['diag']
    emit(HERE/'fine15'/('calibration-'+split)/(stem+'.json'),out)
    print(split,fn[:3],flush=True)

if __name__=='__main__':
    from fusion_eval import read
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(12) as proc:
        for spn in ('dev','eva'):
            list(proc.map(one,[(spn,r) for r in sorted(read(spn+'.json'),key=lambda r:-r['n'])]))
    print('transfer complete')
