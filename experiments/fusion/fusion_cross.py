"""Cross every internal readout with robust external estimators using fixed contrasts."""
from fusion_eval import *
from exploration_rules import _rank
from fusion_balance import EST,BLEND,estimators
BSET=('level8','contrast4','level4','equal8')
def cross(a,b,x,r):
    sa=a/(a.max() or 1.)
    u=max(0.,1.-float(sa.mean()**2/max((sa*sa).mean(),1e-300)))
    w=u/(u+r) if u+r>1e-15 else .5
    x4=x**4;x8=x**8;y4,y8=b
    def f(t):return np.sqrt(np.sqrt(t))
    m=2/3
    return {'level8':np.sqrt(f(m*x8+(1.-m)*y8)),'contrast4':f(w*x4+(1.-w)*y4),
            'level4':f(m*x4+(1.-m)*y4),'equal8':np.sqrt(f(.5*x8+.5*y8))}
def one(job):
    sp,r,sign=job;start=time.time()
    f=output('cross',sp,r);fn=r['file'];n=r['n']
    ref=read(D/'balance-scores'/sp/f.name)
    assert ref['file']==fn and ref['sign']==read(D/'balance.json')['sign']
    raw=loadpack(sp,'raw',r)
    z0,b0,h=existing(sp,r)
    y,w=grade.observed(r);y=y.astype(bool);regions=masks(y)
    tie=np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(fn.encode()).digest()[:8],'big'))).permutation(n)
    hh=h/(h.max() or 1.)
    rh=max(0.,1.-float(hh.mean()**2/max((hh*hh).mean(),1e-300)))
    u=_rank(h);b=(u**4,u**8)
    data={};diag={}
    for i in INNER:
        z=z0 if i=='mean' else aligned(raw,n,'raw',i)
        data[i]={};diag[i]={}
        for j,a in estimators(z).items():
            ss=cross(a,b,_rank(a),rh)
            # Batch by internal operator to reuse metric geometry.
            if j=='mean':pack={}
            for k,v in ss.items():pack[j+'/'+k]=v
        data[i]=grade_many(y,pack,w)
        if sp=='eva':diag[i]={k:health(v,y,regions,tie)for k,v in pack.items()}
        if i=='mean':
            for label,value in data[i].items():
                op,mode=label.split('/')
                assert abs(value-ref['data']['balance'][op][mode])<1.e-9,(fn,op,mode)
                if sp=='eva':assert diag[i][label]==ref['diag']['balance'][op][mode]
        del pack
    emit(f,dict(file=fn,source=ref['source'],counts=ref['counts'],data={'cross':data},diag={'cross':diag},sign=sign))
    print(sp,fn[:3],round(time.time()-start,1),flush=True)
def main():
    from explore import data_check
    data_check()
    inf=dict(parent=stamp(),balance=read(D/'balance.json')['sign'],operators=list(INNER),outer=list(EST),blends=BSET,
             sha={f:sha(f)for f in ('fusion_cross.py','fusion_balance.py')})
    sign=hashlib.sha256(json.dumps(inf,sort_keys=True).encode()).hexdigest()
    p=D/'cross.json'
    if p.exists():assert read(p)['sign']==sign
    else:emit(p,dict(**inf,sign=sign,time=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    jobs=[(sp,r,sign)for sp in ('dev','eva')for r in sorted(read(sp+'.json'),key=lambda r:-r['n'])]
    active={};attempt={};workers=13
    with ProcessPoolExecutor(workers) as ex:
        while True:
            for f,v in list(active.items()):
                if v.done():
                    del active[f]
                    try:v.result()
                    except Exception:
                        traceback.print_exc()
                        if attempt[f]>=3:raise
            left=False
            for sp,r,key in jobs:
                f=output('cross',sp,r)
                if f.exists():continue
                left=True
                if len(active)>=workers*2:break
                if f in active or not cache(sp,'raw',r).exists():continue
                active[f]=ex.submit(one,(sp,r,key))
                attempt[f]=attempt.get(f,0)+1
            if not active and not left:break
            time.sleep(4)
    print('cross complete')
if __name__=='__main__':main()
