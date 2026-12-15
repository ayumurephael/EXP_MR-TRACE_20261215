"""Official TSB scoring. Only this stage reopens the label column."""
from base import *
import time,sys,traceback,pandas as pd
from concurrent.futures import ProcessPoolExecutor,as_completed
from shifted_attention.evaluation.tsad import backend,inventory,TSB_METRICS
from shifted_attention.evaluation.tsb_grid import _metrics
from metric_tiles import install
from intervals import install as mark

period,compute=backend(DATA,False)
def observed(row):
    f=DATA/'TSB-AD-M'/row['file']
    assert sha(f)==row['source_sha']
    frame=pd.read_csv(f)
    frame=frame.loc[frame.drop(columns='Label').notna().all(axis=1)]
    assert len(frame)==row['n'] and set(frame.Label.unique())=={0,1}
    return frame.Label.to_numpy(dtype=int),int(period(frame.drop(columns='Label').iloc[:,:1].to_numpy(dtype='float64'),rank=1))
def one(job):
    m,s,r=job; name=Path(r['file']).stem
    d=taskdir(m,s); dest=d/'rows'/(name+'.json')
    path=d/'scores'/(name+'.npz')
    with np.load(path) as a:
        assert str(a['model'])==m and int(a['step'])==s and str(a['source'])==r['source_sha']
        ckhash=str(a['checkpoint'])
        z=a['score']
    y,w=observed(r)
    assert z.shape==y.shape and np.isfinite(z).all()
    scores=_metrics(compute(y,z,w))
    emit(dest,dict(**r,metrics=scores,period=w,model=m,step=s,checkpoint_sha256=ckhash,
                   score_sha256=hashlib.sha256(z.tobytes()).hexdigest(),dataset=r['file'].split('_id_')[0].split('_',1)[-1]))
def publish(m,s,rows):
    d=taskdir(m,s); rec=[read(d/'rows'/(Path(r['file']).stem+'.json')) for r in rows]
    assert len(rec)==180
    dig={r['checkpoint_sha256'] for r in rec}
    src=ck(m,s)
    expected=sha(src)
    if src.parent==HERE/'weights':
        info=read(src.with_suffix('.json'))
        assert info['weights']==expected
        expected=info['checkpoint']
    assert len(dig)==1 and next(iter(dig))==expected
    for a,b in zip(rec,rows):
        assert a['file']==b['file'] and a['step']==s and a['model']==m
    metrics={k:float(np.mean([a['metrics'][k] for a in rec])) for k in TSB_METRICS}
    files={a['file']:dict(path='scores/'+Path(a['file']).stem+'.npz',vus_pr=a['metrics']['VUS-PR']) for a in rec}
    emit(d/'summary.json',dict(step=s,model=m,architecture_id=ARCH[m],files=files,checkpoint_sha256=next(iter(dig)),metrics=metrics,series=rec))
    print('COMPLETE',m,s,metrics,flush=True)
if __name__=='__main__':
    rows=read('eva.json')
    assert len(rows)==180 and {r['file'] for r in rows}=={p.name for p in inventory(DATA,'M',False)}
    install(False);mark(False)
    with ProcessPoolExecutor(9) as ex:
        while True:
            jobs=[];left=0
            for m,s in order():
                d=taskdir(m,s)
                if (d/'summary.json').exists():continue
                left+=1
                if not d.exists():continue
                preds={p.stem for p in (d/'scores').glob('*.npz')}
                complete={p.stem for p in (d/'rows').glob('*.json')}
                if len(complete)==len(rows):publish(m,s,rows);continue
                jobs.extend((m,s,r) for r in rows if Path(r['file']).stem in preds-complete)
            if not left:break
            if jobs:
                for future in as_completed([ex.submit(one,j) for j in jobs]):
                    try:future.result()
                    except Exception:traceback.print_exc()
                print('graded batch',len(jobs),flush=True)
            time.sleep(12)
