"""Expose synchronized pre-aggregation internal logits without changing the trained model or ATF."""
import sys,time,traceback,os
from pathlib import Path
import a100,torch
from base import *
import detector,neural50
from detector import starts,block_view,normalize_window
from work import claim
from shifted_attention import multiresolution as mr
D=HERE/'fusion51'
W=HERE/'weights/mr22000.pt'
META=read(W.with_suffix('.json'))
GRIDS=(1,2,4,8,16,32)
def cache(split,view,row):
    return D/'raw'/split/view/(Path(row['file']).stem+'.npz')
class BranchReader(detector.Reader):
    def call(self):
        orig=mr.equivalent
        out=[]
        def observe(z,ok):
            v,mask=orig(z,ok)
            out.append(torch.cat((z.float().masked_fill(~ok,torch.nan),v.unsqueeze(-1)),-1))
            return v,mask
        mr.equivalent=observe
        try:
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                self.net(*self.inp,tasks='tsad')
        finally:mr.equivalent=orig
        assert len(out)==1
        return out[0]
    def predict(self,x,use_graph):
        if use_graph:return super().predict(x,True)
        saved=getattr(self,'inp',None)
        b,t,c=x.shape
        self.inp=(torch.tensor(x,device='cuda'),torch.ones((b,t,c),device='cuda',dtype=torch.bool),torch.arange(t,dtype=torch.float64,device='cuda').expand(b,-1),torch.ones((b,c),device='cuda',dtype=torch.bool))
        try:return self.call().float().cpu().numpy()
        finally:self.inp=saved
    def windows(self,x):
        n,c=x.shape;pos=starts(n,2048,512);k=min(n,2048);key=(k,c)
        batch=min(self.batches.get(key,min(12,max(1,88//c))),len(pos))
        graph=k==2048 and (len(pos)>=4*batch or self.key==(batch,k,c))
        result=np.empty((len(pos),k,4),dtype=np.float32)
        i=0
        while i<len(pos):
            sl=pos[i:i+batch]
            norm=[normalize_window(x[j:j+k])[0] for j in sl]
            pack=np.ascontiguousarray(np.stack(norm+[norm[-1]]*(batch-len(sl))))
            try:
                y=self.predict(pack,graph)
                if i==0 and batch>1:
                    single=self.predict(pack[:1],False)
                    if np.max(abs(single[0,:,-1]-y[0,:,-1]))>1e-6:
                        batch//=2;self.batches[key]=batch;continue
            except (RuntimeError,ArithmeticError) as err:
                if graph:self.clear();graph=False;continue
                if not isinstance(err,torch.cuda.OutOfMemoryError) or batch==1:raise
                self.clear();batch//=2;self.batches[key]=batch;continue
            result[i:i+len(sl)]=y[:len(sl)]
            i+=len(sl)
        assert np.isfinite(result).all(), 'missing branch support'
        return result
def rebuild(a,n):
    z=np.zeros(n);hits=np.zeros(n,int)
    pos=starts(n,2048,512);assert len(pos)==len(a)
    for j,b in zip(pos,a):
        z[j:j+len(b)]+=b[:,-1];hits[j:j+len(b)]+=1
    assert hits.min()>=1
    return z/hits
@torch.inference_mode()
def run(net,r,split,view):
    p=cache(split,view,r)
    t=time.time()
    x=observations(r)
    pack=dict(filename=r['file'],source=r['source_sha'],checkpoint=META['checkpoint'],view=view)
    if view=='raw':
        ref=np.load(taskdir('mr',22000,split)/'scores'/p.name)
        assert str(ref['checkpoint'])==META['checkpoint'] and str(ref['source'])==r['source_sha']
    else:ref=None
    b=np.zeros(len(x));error=0.
    for d in GRIDS:
        u,clock=block_view(x,d) if view=='raw' else neural50._grid(x,d,'increment')
        a=net.windows(u)
        z=rebuild(a,len(u))
        if ref is not None:error=max(error,float(np.max(abs(z-ref['z'+str(d)]))))
        pack['w'+str(d)]=a
        b+=np.logaddexp(0.,np.interp(np.arange(len(x)),clock,z))
    b/=6.
    if ref is not None:
        y=ref['score'];ref.close()
    else:
        y=np.load(HERE/'analysis50'/(split+'_gpu')/'increment'/p.with_suffix('.npy').name)
    error=max(error,float(np.max(np.abs(y-b))))
    if error>1e-6:raise ArithmeticError((error,r['file']))
    emit(p,dict(**pack,error=error))
    print(time.strftime('%H:%M:%S'),split,view,p.stem,round(time.time()-t,2),'maxerr',error,flush=True)
def order_rows(split):
    def key(r):
        i=int(r['file'][:3])
        return (i not in (16,166,182,199,51,20,112,163,193),-r['n']*r['channels'])
    return sorted(read(split+'.json'),key=key)
def main():
    assert sha(W)==META['weights'] and META['step']==22000
    assert sha(mr.__file__)=='c1b23627b6cbd0d6ef9a12b10e01b477d9288e1f71eafbd3176e96ff3c92ef26'
    torch.cuda.set_per_process_memory_fraction(.095)
    net=BranchReader(W,'mr')
    phases=[('dev','raw'),('eva','raw'),('dev','increment'),('eva','increment')]
    if 'smoke' in sys.argv:
        for view in ['raw','increment']:run(net,next(r for r in read('eva.json') if r['file'].startswith('016_')),'eva',view)
        return
    for split,view in phases:
        todo=order_rows(split)
        for r in todo:
            p=cache(split,view,r)
            if p.exists():continue
            with claim(p.with_suffix('.lock')) as ok:
                if not ok or p.exists():continue
                for i in range(3):
                    try:run(net,r,split,view);break
                    except Exception:
                        traceback.print_exc();net.clear();time.sleep(5)
                else:raise RuntimeError(str(p))
    print('finished')
if __name__=='__main__':main()
