"""Use the published full-file scoring rule. Capture ONLY fixed full-length shapes after parity checks."""
from base import *
import gc,torch,time
from shifted_attention.evaluation.inference import Predictor,starts
from shifted_attention.evaluation.softplus import SixScaleSoftplus,block_view,normalize_window
from shifted_attention.train import execution_config

class Reader:
    def __init__(self,checkpoint,m):
        self.pred=Predictor(checkpoint,'cuda')
        self.net=self.pred.model
        assert self.net.config.architecture_id==ARCH[m]
        self.sha=sha(checkpoint)
        self.ref=SixScaleSoftplus(self.net)
        self.graph=self.key=None
        self.batches={}
        print('loaded',checkpoint,self.sha,flush=True)
    def call(self):
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            return self.net(*self.inp,tasks='tsad')['anomaly_logits']
    def clear(self):
        self.key=self.graph=self.inp=self.out=None
        gc.collect();torch.cuda.empty_cache()
    def setup(self,x):
        b,t,c=x.shape
        self.clear()
        self.inp=(torch.tensor(x,device='cuda'),torch.ones((b,t,c),device='cuda',dtype=torch.bool),torch.arange(t,dtype=torch.float64,device='cuda').expand(b,-1),torch.ones((b,c),device='cuda',dtype=torch.bool))
        st=torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            trial=self.call()
        torch.cuda.current_stream().wait_stream(st)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):self.out=self.call()
        g.replay()
        if not torch.equal(trial,self.out):raise ArithmeticError('replay drift')
        self.key=x.shape;self.graph=g
    def predict(self,x,use_graph):
        if use_graph:
            if self.key!=x.shape:
                self.setup(x)
            else:
                self.inp[0].copy_(torch.from_numpy(x))
                self.graph.replay()
            return self.out.float().cpu().numpy().copy()
        return self.ref._predict_batch([(v,np.ones_like(v,dtype=bool)) for v in x])[0]
    def view(self,x):
        n,c=x.shape
        pos=starts(n,2048,512);k=min(n,2048)
        key=(k,c)
        batch=min(self.batches.get(key,min(12,max(1,88//c))),len(pos))
        i=0;z=np.zeros(n);hits=np.zeros(n,dtype=np.int32)
        graph=(k==2048 and (len(pos)>=4*batch or self.key==(batch,k,c)))
        while i<len(pos):
            sl=pos[i:i+batch]
            norm=[normalize_window(x[j:j+k])[0] for j in sl]
            pack=np.ascontiguousarray(np.stack(norm+[norm[-1]]*(batch-len(sl))))
            try:
                logits=self.predict(pack,graph)
                if i==0 and batch>1:
                    single=self.predict(pack[:1],False)
                    if np.max(np.abs(single[0]-logits[0]))>1e-6:
                        batch//=2;self.batches[key]=batch;continue
            except (RuntimeError,ArithmeticError) as e:
                if graph:
                    print('eager fallback',c,batch,str(e)[:100],flush=True)
                    self.clear();graph=False;continue
                if not isinstance(e,torch.cuda.OutOfMemoryError) or batch==1:raise
                self.clear();batch//=2;self.batches[key]=batch;continue
            for j,w in zip(sl,logits):
                z[j:j+k]+=w;hits[j:j+k]+=1
            i+=len(sl)
        assert hits.min()>0
        return z/hits
    @torch.inference_mode()
    def infer(self,x):
        out={}
        for d in self.ref.resolutions:
            v,centers=block_view(x,d)
            out['z'+str(d)]=self.view(v)
        return out
def channels(n,a):
    for d in (1,2,4,8,16,32):
        j=np.arange(0,n,d)
        yield np.interp(np.arange(n),(j+np.minimum(n,j+d)-1)*.5,a['z'+str(d)])
def fusion(n,a):
    return sum(np.logaddexp(0.,z) for z in channels(n,a))/6.
if __name__=='__main__':
    import sys
    m,s=sys.argv[1],int(sys.argv[2]);src=ck(m,s)
    assert src.is_file(),src
    torch.cuda.set_per_process_memory_fraction(5*2**30/torch.cuda.get_device_properties(0).total_memory)
    r=Reader(src,m)
    for n,c in [(215,3),(4102,19)]:
        x=np.random.default_rng(17).normal(size=(n,c)).astype('float32')
        a=fusion(n,r.infer(x));b=r.pred.outer_scores(x)[0]
        print(n,c,'parity',np.max(abs(a-b)),torch.cuda.max_memory_allocated()/2**30,flush=True)
        np.testing.assert_allclose(a,b,atol=1e-6,rtol=0)
