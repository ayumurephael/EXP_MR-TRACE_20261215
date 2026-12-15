"""Matched 14 x 16 fixed grid; dev and Eva receipts are separated, no learned coefficients."""
import os,time,sys,datetime,traceback
from concurrent.futures import ProcessPoolExecutor
import a100,grade
from base import *
from branch_dump import cache,META,D
from detector import channels
from fusion_ops import *
from exploration_rules import _rank
from vusgrid import grade_many
PLAN={'outer':('raw','mix'),'raw':('raw','mix'),'twin':('delta','both')}
def manifest():
    return dict(inner=INNER,outer=OUTER,modes=MODES,sha={**fingerprint(),'fusion_eval.py':sha('fusion_eval.py')},checkpoint=META['checkpoint'])
def output(stage,split,r):
    return D/'scores'/stage/split/(Path(r['file']).stem+'.json')
def loadpack(split,view,r):
    with np.load(cache(split,view,r)) as a:
        assert str(a['filename'])==r['file'] and str(a['checkpoint'])==META['checkpoint']
        assert str(a['source'])==r['source_sha'] and str(a['view'])==view and float(a['error'])<=1e-6
        return {k:a[k] for k in a.files}
def existing(split,r):
    stem=Path(r['file']).stem
    with np.load(taskdir('mr',22000,split)/'scores'/(stem+'.npz')) as a:
        assert str(a['source'])==r['source_sha'] and str(a['checkpoint'])==META['checkpoint']
        z=np.stack(list(channels(r['n'],a)))
        b=a['score']
        assert np.array_equal(sum(sp(z))/6,b)
    h=np.load(HERE/'analysis50'/(split+'_gpu')/'increment'/(stem+'.npy'))
    assert b.shape==h.shape==(r['n'],) and np.isfinite(h).all()
    return z,b,h
def alarm(a,y,tie,p):
    normal=a[~y];k=len(normal)*p//100
    if k==0:return a>normal.max()
    v=np.partition(normal,-k)[-k]
    need=k-int((normal>v).sum())
    equal=tie[(a==v)&~y]
    hit=(a>v)|((a==v)&(tie>=np.partition(equal,-need)[-need]))
    assert int(hit[~y].sum())==k
    return hit
def masks(y):
    events=np.flatnonzero(np.diff(np.r_[0,y,0])).reshape(-1,2)
    mid=np.zeros(len(y),bool);short=np.zeros_like(mid);ev=[]
    for l,h in events:
        if h-l<512:short[l:h]=True
        else:
            j=l+(h-l+2)//3;end=l+(2*(h-l)+2)//3
            mid[j:end]=True;ev.append((l,h,j,end))
    return mid,short,ev
def health(score,y,regions,tie):
    mid,short,events=regions
    out=[]
    for p in (1,5):
        hit=alarm(score,y,tie,p)
        out.extend([int(hit[mid].sum()),int(hit[short].sum()),sum(int(hit[l:h].any() and not hit[j:e].any()) for l,h,j,e in events)])
    return out
def runfile(job):
    stage,split,r,sign=job
    a=output(stage,split,r)
    if a.exists():return
    t=time.time();fn=r['file'];n=r['n']
    z0,b0,h0=existing(split,r)
    raw=loadpack(split,'raw',r) if stage!='outer' else {}
    inc=loadpack(split,'increment',r) if stage=='twin' else {}
    modes=PLAN[stage]
    y,w=grade.observed(r);y=y.astype(bool)
    tie=np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(fn.encode()).digest()[:8],'big'))).permutation(n)
    regions=masks(y)
    data={m:{} for m in modes};diag={m:{} for m in modes}
    current=('mean',) if stage=='outer' else INNER
    brank=_rank(b0)**2;hrank=_rank(h0)**2
    for k in current:
        z=z0 if stage=='outer' else aligned(raw,n,'raw',k)
        q=pool(z)
        if k=='mean':
            assert np.max(abs(z-z0))<=1e-6
            assert np.max(abs(q['mean']-b0))<=1e-6
        if stage=='twin':
            side=pool(aligned(inc,n,'increment',k))
            if k=='mean':assert np.max(abs(side['mean']-h0))<=1e-6
            x={j:_rank(side[j])**2 for j in OUTER}
            banks={'delta':{j:np.sqrt((brank+x[j])*.5) for j in OUTER},
                   'both':{j:np.sqrt((_rank(q[j])**2+x[j])*.5) for j in OUTER}}
        else:
            banks={'raw':q,'mix':{j:np.sqrt((_rank(q[j])**2+hrank)*.5) for j in OUTER}}
        for mode,ss in banks.items():
            data[mode][k]=grade_many(y,ss,w)
            if split=='eva':
                diag[mode][k]={j:health(v,y,regions,tie) for j,v in ss.items()}
            if k=='mean' and split=='eva':
                value=data[mode][k]['mean']
                if mode=='raw':ref=read(taskdir('mr',22000)/'rows'/a.name)['metrics']['VUS-PR']
                else:ref=next(q for f,q,_ in read(HERE/'analysis50/verified-lock.json')['methods'][0]['eva']['pairs'] if f==fn)
                assert abs(value-ref)<1e-8,(mode,value,ref,fn)
        del banks
    counts=[int(regions[0].sum()),int(regions[1].sum()),len(regions[2])]
    emit(a,dict(file=fn,n=n,source=read('disjoint.json')[fn][2],raw_sha=r['source_sha'],period=w,sign=sign,
                 data=data,diag=diag,counts=counts,error=max(float(raw.get('error',0)),float(inc.get('error',0)))))
    print(stage,split,fn,round(time.time()-t,1))
def stamp():
    return hashlib.sha256(json.dumps(manifest(),sort_keys=True).encode()).hexdigest()
def main():
    from explore import data_check
    data_check();sign=stamp()
    book=D/'plan.json'
    if book.exists():assert read(book)['sign']==sign
    else:emit(book,dict(sign=sign,time=datetime.datetime.now(datetime.timezone.utc).isoformat(),**manifest()))
    workers=int(os.environ.get('FUSION_WORKERS','18'))
    jobs=[(phase,split,r,sign) for phase in PLAN for split in ['dev','eva'] for r in sorted(read(split+'.json'),key=lambda r:-r['n'])]
    live={};attempt={}
    with ProcessPoolExecutor(workers) as ex:
        while True:
            for a,f in list(live.items()):
                if f.done():
                    del live[a]
                    try:f.result()
                    except Exception:
                        traceback.print_exc()
                        if attempt[a]>=3:raise
            if len(live)<workers*2:
                left=0
                for stage,split,r,token in jobs:
                    a=output(stage,split,r)
                    if a.exists():continue
                    left+=1
                    if a in live or len(live)>=workers*2:continue
                    if stage!='outer' and not cache(split,'raw',r).exists():continue
                    if stage=='twin' and not cache(split,'increment',r).exists():continue
                    attempt[a]=attempt.get(a,0)+1
                    live[a]=ex.submit(runfile,(stage,split,r,token))
                if not live and not left:break
            time.sleep(4)
    print('all scores complete')
if __name__=='__main__':main()
