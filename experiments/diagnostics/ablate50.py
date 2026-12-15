"""All checkpoints, same arrays, same labels, same official VUS-PR grid. No inference changes."""
from base import *
import a100,detector,grade
from TSB_AD.evaluation.basic_metrics import basic_metricor
from metric_tiles import volume
from concurrent.futures import ProcessPoolExecutor,as_completed
from time import time
D=HERE/'analysis50'
pairs=[('mr',22000),('trace',16000)]
def one(job):
    r,pinned=job;fn=Path(r['file']).stem
    y,w=grade.observed(r)
    out=D/'pairs'/(fn+'.json') if pinned else D/'all'/(fn+'.json')
    if out.exists():return read(out)
    g=basic_metricor()
    def score(u):
        assert u.shape==y.shape and np.isfinite(u).all()
        return float(volume(g,y,u,w)[-1])
    d=dict(file=r['file'],values={})
    for m,s in (pairs if pinned else [p for p in order() if p not in pairs]):
        root=taskdir(m,s)
        ref=read(root/'rows'/(fn+'.json'))
        assert ref['period']==w and ref['source_sha']==r['source_sha'] and ref['checkpoint_sha256']==read('weights/'+m+str(s)+'.json')['checkpoint']
        with np.load(root/'scores'/(fn+'.npz')) as a:
            assert str(a['source'])==r['source_sha'] and str(a['checkpoint'])==ref['checkpoint_sha256']
            z=a['z1']
            single=score(np.logaddexp(0.,z))
            assert hashlib.sha256(a['score'].tobytes()).hexdigest()==ref['score_sha256']
            v={'raw':single,'six':ref['metrics']['VUS-PR']}
            if pinned:
                assert np.array_equal(detector.fusion(len(y),a),a['score'])
                assert abs(score(a['score'])-v['six'])<1e-9
                v['sigmoid']=score(1./(1+np.exp(-z)))
                v['three']=score(sum(np.logaddexp(0.,u) for i,u in enumerate(detector.channels(len(y),a)) if i in (0,3,5))/3.)
                v['logit']=score(sum(detector.channels(len(y),a))/6.)
        d['values'][m+str(s)]=v
    d['source']=ref['dataset']
    emit(out,d)
    return d
def run():
    rows=read('eva.json')
    assert len(rows)==len(set(r['file'] for r in rows))==180
    with ProcessPoolExecutor(36) as ex:
        combined={}
        for pinned in [True,False]:
            t=time()
            jobs=[ex.submit(one,(row,pinned)) for row in sorted(rows,key=lambda r:-r['n'])]
            for i,j in enumerate(as_completed(jobs)):
                d=j.result();combined.setdefault(d['file'],d)['values'].update(d['values'])
                if i%15==14:print('done',pinned,i+1,round(time()-t,1))
            summary={k:{key:np.mean([r['values'][k][key] for r in combined.values()]) for key in val} for k,val in d['values'].items()}
            print(summary)
            emit(D/'ablate.json',dict(rows=combined,full=not pinned))
if __name__=='__main__':run()
