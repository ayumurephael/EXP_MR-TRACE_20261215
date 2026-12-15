"""AERCA endpoint scoring. Preserve all endpoints and the pinned author POT implementation."""
from pathlib import Path
import os
import subprocess
import sys
import time

import numpy as np
import torch

from rca_protocol import FIELDS,PANELS
from shifted_attention.evaluation.inference import normalizer


def inputs(ids,record,w,center,scale,device):
    """Build windows without reading an adjacent event. The first w-1 windows are partial."""
    t,n=record.shape[1:]
    event,ends=np.divmod(ids,t)
    starts=np.maximum(0,ends-w+1)
    pick=starts[:,None]+np.arange(w)
    rows=pick<=ends[:,None]
    raw=record[event[:,None],np.minimum(pick,t-1)]
    obs=rows[...,None]&np.isfinite(raw)
    x=np.where(obs,np.clip((raw-center)/scale,-30,30),0).astype('f')
    arrays=(x,obs,np.tile(np.arange(w,dtype='d'),(len(ids),1)),np.ones((len(ids),n),bool),rows)
    return [torch.as_tensor(v,device=device) for v in arrays]


def metrics(d):
    m=d["metrics"]
    v=m["code_variable_at_labelled_times"]
    pot=m["code_joint_POT"]
    return dict(zip(FIELDS["AERCA"],[v["1"],v["3"],v["Avg@10"],m["paper_event_root_union"]["Avg@10"],
                                     pot["Avg@500"],pot["1"],pot["100"]],strict=True))


class Replay:
    """Fixed shape per graph, data updated every call, first and last full batches audited."""
    def __init__(self,model,use_graph):
        self.model=model
        self.use_graph=use_graph
        self.shape=None
        self.graph=None

    def eager(self,data):
        d=self.model(*data,tasks="rca")
        return d["root_logits"],d["root_valid"]

    def __call__(self,data,batch,verify):
        shape=tuple(data[0].shape)
        if not self.use_graph or shape[0]!=batch or shape[1]!=3 or shape[2] not in (20,40):
            return self.eager(data)
        if shape!=self.shape:
            self.graph=None
            self.static=[v.clone() for v in data]
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self.eager(self.static)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.value,self.mask=self.eager(self.static)
            self.shape=shape
            verify=True
        for dst,src in zip(self.static,data):
            dst.copy_(src)
        self.graph.replay()
        if verify:
            value,mask=self.eager(data)
            if not (torch.equal(value,self.value) and torch.equal(mask,self.mask)):
                raise RuntimeError("Captured model diverges from eager output. Retry with --no-graphs.")
        return self.value,self.mask


@torch.inference_mode()
def score(x,healthy,w,device,runner,verbose=False):
    center,scale=normalizer(healthy.reshape(-1,healthy.shape[-1]))
    total,n=x.shape[0]*x.shape[1],x.shape[2]
    check_ids=np.unique(np.minimum(total-1,[0,1,2,w,x.shape[1]-1,total-1]))
    args=inputs(check_ids,x,w,center,scale,device)
    gold=runner.model(*args)
    logits,valid=runner.eager(args)
    torch.testing.assert_close(logits,gold["root_logits"],rtol=1e-5,atol=1e-5)
    torch.testing.assert_close(valid,gold["root_valid"])
    error=(logits-gold["root_logits"]).abs().max().item()
    batch=min(768,max(16,4800//n))
    result=np.empty((total,n),dtype="f")
    for lo in range(0,total,batch):
        hi=min(lo+batch,total)
        data=inputs(np.arange(lo,hi),x,w,center,scale,device)
        logits,mask=runner(data,batch,lo==0 or (total-hi)<batch)
        if not bool(mask.all()):
            raise RuntimeError("Missing channel at registered AERCA endpoint")
        result[lo:hi]=logits.float().sigmoid().cpu().numpy()
        if verbose and ((lo//batch)%200==0 or hi==total):
            print(f"AERCA {hi}/{total} endpoints",flush=True)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite AERCA score")
    return result.reshape(x.shape),error


def evaluate(sweep,script):
    from rca_run import P,sha,check,read,save
    base=P/"data/extended/aerca"
    files=sorted(base.glob("*/*/manifest.json"),
                 key=lambda p:(p.parent.parent.name in ("lorenz96","lotka_volterra"),str(p)))
    check(len(files),22,"AERCA panel count")
    dest=sweep.out/"aerca"
    dest.mkdir(exist_ok=True)
    graphic=Replay(sweep.net,sweep.device.startswith("cuda") and not sweep.args.no_graphs)
    for f in files:
        start=time.monotonic()
        folder=f.parent
        slug="-".join(folder.relative_to(base).parts)
        if sweep.done("AERCA",slug):
            continue
        check(sha(f),PANELS["AERCA",slug][1],slug)
        meta=read(f)
        print("AERCA",slug,flush=True)
        for name,h in meta['sha256'].items():
            check(sha(folder/name),h,name)
        target=dest/(slug+".npy")
        receipt=dest/(slug+".receipt")
        x=np.load(folder/"values.npy",mmap_mode="r",allow_pickle=False)
        mark=dict(checkpoint_sha256=sweep.cksha,panel_sha256=sha(f))
        if receipt.exists():
            note=read(receipt)
            check({k:note[k] for k in mark},mark,"AERCA scores belong to a different panel/checkpoint")
            check(sha(target),note["scores_sha256"],"AERCA endpoint file")
        else:
            healthy=np.load(folder/"normal.npy",mmap_mode="r",allow_pickle=False)
            w=2*meta["options"]["window_size"]+1
            result,error=score(x,healthy,w,sweep.device,graphic,verbose=True)
            temp=target.with_suffix(".partial.npy")
            np.save(temp,result,allow_pickle=False)
            temp.replace(target)
            note=dict(**mark,scores_sha256=sha(target),native_root_parity_max_abs=error,
                      score_precision="float32",width=w,shape=list(x.shape))
            save(receipt,note)
        output=dest/(slug+".json")
        scratch=output.with_suffix(".partial.json")
        # Use the registered program unchanged. AC* is transductive, not a threshold transfer claim.
        subprocess.run([sys.executable,str(script),"--panel",str(folder),"--scores",str(target),
                        "--fit-author-pot","--output",str(scratch)],cwd=script.parent,check=True)
        d=read(scratch)
        check(d["input_sha256"],note["scores_sha256"],"AERCA input checksum")
        check(d["panel_sha256"],note["panel_sha256"],"AERCA panel checksum")
        check(d["pot_policy"],"upstream-transductive","AERCA POT")
        d.update(note)
        d.update(architecture_id=sweep.net.config.architecture_id,elapsed_seconds=time.monotonic()-start)
        save(output,d)
        sweep.add("AERCA",slug,d["events"],d["panel_sha256"],metrics(d),output)
