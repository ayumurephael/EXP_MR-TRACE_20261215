"""Additional fixed combinations, scored only after each complete unlabelled readout."""
from fusion_eval import *
import branch_normalize as bn
import fusion_pair as fp
def array_stats(z):
    u=np.logaddexp(0.,z)
    return dict(n=len(z),sums=z.sum(0,dtype=float).tolist(),maxes=z.max(0).tolist(),mass=u.sum(0,dtype=float).tolist(),
                win=np.bincount(np.argmax(z,1),minlength=3).tolist(),above=int((z[:,1:].max(1)>z[:,0]).sum()))
def calibrated(split,r):
    raw=loadpack(split,'raw',r)
    n=r['n'];stats={};sums={};low={};high={};squares={}
    for d in DIMS:
        a=raw['w'+str(d)][...,:3]
        stats[str(d)]=array_stats(a.reshape(-1,3).astype(float))
        grid=clock(n,d,'raw')
        z=np.stack([np.interp(np.arange(n),grid,v) for v in merge(a,len(grid)).T])
        for k,v in bn.calibrate(z).items():
            sums[k]=sums.get(k,0)+v;squares[k]=squares.get(k,0)+v*v
            low[k]=np.minimum(low.get(k,np.inf),v);high[k]=np.maximum(high.get(k,-np.inf),v)
    return {k:dict(mean=sums[k]/6,trim=(sums[k]-low[k]-high[k])/4,rms=np.sqrt(squares[k]/6)) for k in bn.KEYS},stats
def one(job):
    stage,split,r,sign=job
    path=output(stage,split,r);t=time.time()
    z,b,h=existing(split,r);stats={}
    y,w=grade.observed(r);y=y.astype(bool)
    tie=np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(r['file'].encode()).digest()[:8],'big'))).permutation(len(y))
    regions=masks(y)
    data={};diag={}
    def put(mode,k,bank):
        data.setdefault(mode,{})[k]=grade_many(y,bank,w)
        if split=='eva':diag.setdefault(mode,{})[k]={j:health(v,y,regions,tie) for j,v in bank.items()}
    if stage=='extra':
        banks,stats=calibrated(split,r)
        for k,bank in banks.items():
            put('cal',k,bank)
            put('calmix',k,{j:pair(v,h) for j,v in bank.items()})
    elif stage=='pair':
        for k,a in pool(z).items():
            v=fp.combine(a,h)
            assert set(v)==set(fp.PAIRS)
            put('pair',k,v)
    else:raise KeyError(stage)
    emit(path,dict(file=r['file'],source=read('disjoint.json')[r['file']][2],sign=sign,stats=stats,data=data,diag=diag,counts=[int(regions[0].sum()),int(regions[1].sum()),len(regions[2])]))
    print(stage,split,r['file'][:3],round(time.time()-t,1))
def main():
    from explore import data_check
    data_check()
    plan=dict(parent=stamp(),names=bn.KEYS,pairs=fp.PAIRS,sha={f:sha(f) for f in ('fusion_extra.py','branch_normalize.py','fusion_pair.py')})
    sig=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    p=D/'added.json'
    if p.exists():assert read(p)['sign']==sig
    else:emit(p,dict(**plan,sign=sig,time=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    jobs=[(s,sp,r,sig) for s in ('extra','pair') for sp in ('dev','eva') for r in sorted(read(sp+'.json'),key=lambda a:-a['n'])]
    with ProcessPoolExecutor(14) as ex:
        while True:
            todo=[j for j in jobs if not output(*j[:3]).exists()]
            if not todo:break
            ready=[j for j in todo if j[0]!='extra' or cache(j[1],'raw',j[2]).exists()]
            if ready:list(ex.map(one,ready,chunksize=1))
            else:time.sleep(10)
    print('calibration & pair complete')
if __name__=='__main__':main()
