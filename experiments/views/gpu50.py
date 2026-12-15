"""External view ablations use only the mr22000 inference export. Never load ground truth in this process."""
import sys,time,os
import a100,torch
from base import *
from work import claim
import neural50 as N
from study50 import candidate,ckcheck,D
KINDS=('long',*N.KINDS)
def long(model,x):
    from shifted_attention.evaluation.softplus import block_view
    d=64;n=len(x);v=[]
    with torch.inference_mode():
        while d==64 or d*2048<=n*2:
            a,p=block_view(x,d)
            v.append(np.logaddexp(0.,np.interp(np.arange(n),p,model.view(a))))
            d*=2
    return sum(v)/len(v)
def main():
    from detector import Reader
    torch.cuda.set_per_process_memory_fraction(.22)
    meta=ckcheck()
    net=Reader(a100.path('mr',22000),'mr')
    assert net.sha==meta['weights'] and meta['checkpoint']==read('tsb/mr/22000/summary.json')['checkpoint_sha256']
    for split in ('dev','eva'):
        if split=='dev':
            todo=KINDS
        else:
            net.clear()
            while not (D/'lock.json').exists():time.sleep(8)
            lock=read(D/'lock.json')
            for fname in ['neural50.py','gpu50.py','neural_views.py']:
                assert sha(fname)==lock['sha'][fname],fname
            todo=lock['kinds']
        rows=sorted(read(split+'.json'),key=lambda r:-r['n']*r['channels'])
        if todo:
            jobs=[(k,r,candidate(split+'_gpu',r,k)) for k in todo for r in rows]
            for k,r,dest in jobs:
                if dest.exists():continue
                with claim(dest.with_suffix('.lock')) as ok:
                    if not ok or dest.exists():continue
                    t=time.time()
                    x=observations(r)
                    sig=long(net,x) if k=='long' else N.signal(net,x,k)
                    assert sig.shape==(r['n'],) and np.isfinite(sig).all()
                    emit(dest,sig)
                    print(split,k,r['file'],round(time.time()-t,2),round(torch.cuda.max_memory_allocated()/2**30,2))
        print(split,'dispatched',todo)
if __name__=='__main__':main()
