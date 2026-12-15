from base import *
import sys, gc, fcntl,time,traceback
from contextlib import contextmanager
@contextmanager
def claim(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:yield True
def process(m,s,split='eva'):
    global live
    dest=taskdir(m,s,split)
    if (dest/'inferred.json').exists():return True
    rows=read(HERE/(split+'.json'))
    src=ck(m,s)
    if not src.exists():return False
    # Group channels for graph reuse. Dispatch long observations first within count.
    rows=sorted(rows,key=lambda r:(-sum(x["n"] for x in rows if x['channels']==r['channels']),-r['n']))
    for row in rows:
        f=row['file'];p=dest/'scores'/(Path(f).stem+'.npz')
        if p.exists():continue
        with claim(p.with_suffix('.lock')) as ok:
            if not ok or p.exists():continue
            try:
                from detector import Reader,fusion
                if live[0]!=src:
                    if live[1]:live[1].clear()
                    live=[None,None];gc.collect()
                    live=[src,Reader(src,m)]
                begin=time.time()
                x=observations(row)
                a=live[1].infer(x)
                score=fusion(len(x),a)
                if not np.isfinite(score).all():raise ArithmeticError(f)
                emit(p,dict(**a,score=score,checkpoint=live[1].sha,source=row['source_sha'],step=s,model=m))
                print('saved',m,s,split,f,len(x),round(time.time()-begin,2),flush=True)
            except Exception:
                traceback.print_exc();live=[None,None];gc.collect();time.sleep(5)
    if not all((dest/'scores'/(Path(r['file']).stem+'.npz')).exists() for r in rows):return False
    emit(dest/'inferred.json',dict(model=m,step=s,files=len(rows)))
    return True

if __name__=='__main__':
    import torch
    from shifted_attention.evaluation.tsad import inventory
    assert {x.name for x in inventory(DATA,'M',False)}=={x['file'] for x in read('eva.json')}
    torch.cuda.set_per_process_memory_fraction(float(os.getenv('CAP_GB','5'))*2**30/torch.cuda.get_device_properties(0).total_memory)
    live=[None,None]
    while True:
        done=[]
        for m,s in order():
            done.append(process(m,s))
        if all(done):break
        time.sleep(25)
    print('complete')
