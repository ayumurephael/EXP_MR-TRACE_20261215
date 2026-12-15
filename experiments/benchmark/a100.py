"""Run one coherent sweep locally on the A100 node. No mixed per-file selection."""
import os,sys,time
from pathlib import Path
import torch
if not hasattr(torch,"get_autocast_dtype"):
    _amp_enabled=torch.is_autocast_enabled
    torch.is_autocast_enabled=lambda device="cuda": _amp_enabled() if device=="cuda" else torch.is_autocast_cpu_enabled()
    torch.get_autocast_dtype=lambda device: torch.get_autocast_gpu_dtype() if device=="cuda" else torch.get_autocast_cpu_dtype()
import base
from base import read,HERE,emit,sha
def path(m,s):return HERE/'weights'/f'{m}{s}.pt'
base.ck=path
from shifted_attention.evaluation.tsad import inventory,backend
def checks():
    eva=read('eva.json');dev=read('dev.json')
    assert {p.name for p in inventory(base.DATA,'M',False)}=={r['file'] for r in eva}
    assert not {r['source_sha'] for r in dev}&{r['source_sha'] for r in eva}
    print('source',len(eva),len(dev),backend(base.DATA,False)[0])
def portable():
    import detector,work
    original=detector.Reader
    class Bound(original):
        def __init__(self,src,m):
            super().__init__(src,m)
            stamp=read(src.with_suffix('.json'))
            assert self.sha==stamp["weights"] and m==stamp['model']
            self.sha=stamp["checkpoint"]
    detector.Reader=Bound
    work.live=[None,None]
    return work
def verify():
    import numpy as np,detector
    checks()
    reader=detector.Reader(path("mr",16000),'mr')
    for shape in [(233,3),(4102,19),(30721,2),(3200,248)]:
        x=np.random.default_rng(17).normal(size=shape).astype('float32')
        a=detector.fusion(len(x),reader.infer(x));b=reader.pred.outer_scores(x)[0]
        err=float(np.max(abs(a-b)))
        print('parity',shape,err,torch.cuda.max_memory_allocated()/2**30,flush=True)
        assert err<=1e-6
    emit('parity.json',dict(sha=reader.sha,checked=True))
if __name__=='__main__':
    if sys.argv[1]=='verify':verify()
    elif sys.argv[1]=='grade':
        import runpy
        # Multiprocessing on this node uses fork.
        runpy.run_module('grade',run_name='__main__',alter_sys=True)
    else:
        checks()
        assert read('parity.json')['checked']
        work=portable()
        torch.cuda.set_per_process_memory_fraction(.22)
        while True:
            done=0
            for m,s in base.order():
                if not path(m,s).with_suffix('.json').exists():continue
                if work.process(m,s):
                    done+=1
                    if m=='mr' and s==16000:work.process(m,s,'dev')
            if done==18:break
            time.sleep(10)
