"""Direct, unexported checkpoints. Fixed unlabeled development windows and controlled signals."""
from base import *
from shifted_attention.evaluation.inference import Predictor
from shifted_attention.evaluation.softplus import normalize_window
from shifted_attention import multiresolution as mr
import torch,gc
def probes():
    for row in read('dev.json'):
        if row['file'].startswith(('023_','040_','120_')):
            x=observations(row)
            yield row['file'][:3],np.stack([normalize_window(x[j:j+2048])[0] for j in (0,(len(x)-2048)//2,len(x)-2048)])
    rng=np.random.default_rng(17)
    vals=rng.normal(size=(3,2048,4)).astype('float32')
    vals[1,512:1536,:2]+=4;vals[2,1024,0]+=12
    yield 'synthetic',np.stack([normalize_window(q)[0] for q in vals])
@torch.inference_mode()
def run(net,x,bf):
    native=mr.equivalent
    tap=[]
    def recording(z,valid):
        tap.append(z.float())
        return native(z,valid)
    mr.equivalent=recording
    b,t,c=x.shape
    inputs=(torch.tensor(x,device='cuda'),torch.ones((b,t,c),device='cuda',dtype=torch.bool),torch.arange(t,dtype=torch.float64,device='cuda').expand(b,-1),torch.ones((b,c),device='cuda',dtype=torch.bool))
    try:
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf):
            result=net(*inputs,tasks='tsad')
        assert result['anomaly_valid'].all() and len(tap)==1
        return tap[0].cpu().numpy().astype(float),result['anomaly_logits'].float().cpu().numpy()
    finally:mr.equivalent=native
def stats(z):
    z=z.reshape(-1,3);u=np.logaddexp(0.,z)
    return dict(n=len(z),means=z.mean(0).tolist(),maxes=z.max(0).tolist(),share=(u.sum(0)/u.sum()).tolist(),maxcount=np.bincount(z.argmax(1),minlength=3).tolist())
def main():
    torch.cuda.set_per_process_memory_fraction(.095)
    out={};data=list(probes())
    assert len(data)==4
    for k in (22,1,2,4,8,12,16,20,24,28):
        src=ck('mr',k*1000)
        net=Predictor(src,'cuda').model.eval()
        zs=[];summary={}
        for s,x in data:
            z,y=run(net,x,True);zs.append(z);summary[s]=stats(z)
        out[str(k)]=dict(details=summary,**stats(np.concatenate([z.reshape(-1,3) for z in zs])))
        if k==22:
            f=HERE/'weights/mr22000.pt'
            meta=read(f.with_suffix('.json'))
            assert meta['checkpoint']==sha(src) and meta['weights']==sha(f)
            ex=Predictor(f,'cuda',weights_only=True).model.eval()
            weights=ex.state_dict()
            trained=net.state_dict()
            assert all(torch.equal(a,trained[name]) for name,a in weights.items())
            full=[]
            for (s,x),z in zip(data,zs):
                a,b=run(ex,x,True); assert np.array_equal(a,z)
                a,b=run(net,x,False);full.append(a.reshape(-1,3))
            out[str(k)].update(checked_tensors=len(weights),coarse_tensors=sum(n.startswith('coarse.') for n in weights),fp32=stats(np.concatenate(full)))
            del weights,trained,ex
        print(k,out[str(k)]['means'],out[str(k)]['share'])
        emit('orig_probe.json',out)
        del net;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
