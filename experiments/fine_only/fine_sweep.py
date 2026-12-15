"""Fine head only, in both the level and the increment views; no source-specific logic.
Run in the staged benchmark workspace. Inputs are frozen per-window branch caches.
"""
from pathlib import Path
import os, sys, time, datetime, json, hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from base import read, emit, sha, HERE
from fusion_ops import aligned,pool,OUTER
import fusion_joint as grid
import fusion_balance as balanced
import fusion_pair as pair
from vusgrid import grade_many
ROOT=HERE/'fine15'

def one(job):
    from fusion_eval import grade,loadpack
    split,row,sign=job
    start=time.monotonic()
    fn=Path(row['file']).stem
    dest=ROOT/split/(fn+'.json')
    if dest.exists():
        assert read(dest)['sign']==sign
        return
    n=row['n']
    views={}
    total=higher=0
    mass=np.zeros(3)
    for view in ('raw','increment'):
        data=loadpack(split,view,row)
        if view=='increment':
            for d in (1,2,4,8,16,32):
                z=data['w'+str(d)][...,:3].reshape(-1,3)
                total+=len(z)
                higher+=int((z[:,1:].max(1)>z[:,0]).sum())
                mass+=np.logaddexp(0.,z.astype(float)).sum(0)
        views[view]=aligned(data,n,view,'fine')
        del data
    levels=pool(views['raw']);delta=pool(views['increment'])
    left={k:pair._rank(v) for k,v in levels.items()}
    right={k:pair._rank(v) for k,v in delta.items()}
    y,w=grade.observed(row)
    solo=grade_many(y,levels,w)
    base=read(HERE/'fusion51/scores/raw'/split/dest.name)['data']['raw']['fine']
    assert max(abs(v-base[k]) for k,v in solo.items())<1e-10
    robust={}
    for op,a in balanced.estimators(views['raw']).items():
        robust[op]=grade_many(y,balanced.blends(a,delta['mean']),w)
    del levels,delta,views
    joint=grid._grid(left,right,y,w)
    grid._validate(joint)
    for k in ('mean','trim','median','prob'):
        for key,p in [('equal1','mean'),('equal2','rms'),('equal4','l4')]:
            assert abs(robust[k][key]-joint[k+'/mean'][p])<1e-9
    p=HERE/'fusion51/scores/twin'/split/dest.name
    if p.is_file():
        ctrl=read(p)['data']['both']['fine']
        assert max(abs(ctrl[k]-joint[k+'/'+k]['rms'])for k in ctrl)<1e-9
    emit(dest,dict(file=row['file'],source=read(HERE/'disjoint.json')[row['file']][2],
         sign=sign,period=w,solo=solo,robust=robust,joint=joint,n=total,higher=higher,mass=mass.tolist()))
    print(split,fn[:3],round(time.monotonic()-start,2),flush=True)

def main():
    from fusion_eval import cache
    from explore import data_check
    data_check();grid._check_rank_path()
    m=dict(checkpoint=read('fusion51/plan.json')['checkpoint'],readout='fine',external=list(OUTER),
        pair=list(pair.PAIRS),robust=list(balanced.EST),blend=list(balanced.BLEND),cells=3632,
        sha={n:sha(n) for n in ('fine_sweep.py','fusion_ops.py','fusion_joint.py','fusion_balance.py','fusion_pair.py','vusgrid.py')})
    sig=hashlib.sha256(json.dumps(m,sort_keys=True).encode()).hexdigest()
    if (ROOT/'manifest.json').exists():assert read(ROOT/'manifest.json')['sign']==sig
    else:emit(ROOT/'manifest.json',dict(sign=sig,**m,time=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    with ProcessPoolExecutor(int(os.environ.get('FINE_CPUS','20'))) as pool:
        for split in ('dev','eva'):
            pending=sorted(read(split+'.json'),key=lambda r:-r['n'])
            while pending:
                ready=[r for r in pending if cache(split,'increment',r).exists()]
                if ready:
                    list(pool.map(one,[(split,r,sig) for r in ready]))
                    pending=[r for r in pending if r not in ready]
                else:time.sleep(3)
    print('fine complete')
if __name__=='__main__':main()
