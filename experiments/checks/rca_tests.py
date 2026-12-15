"""Offline RCA checks. Small random fixtures only, never publish as measurements."""
import argparse
import json
import os
import statistics
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

HERE=Path.cwd()
from shifted_attention.config import MultiResolutionConfig,TraceConfig
from shifted_attention.model import SRSAACER
from shifted_attention.evaluation.inference import normalizer
from rca_run import Sweep,verify_core,read
from rca_protocol import row,winners,select,STEPS
from rca_endpoints import Replay,score,inputs,metrics

def test_sweep(temp):
    torch.set_num_threads(2)
    rng=np.random.default_rng(17)
    torch.manual_seed(17)
    for name,config in [("trace",TraceConfig),("mr",MultiResolutionConfig)]:
        cfg=config.fixture()
        ck=temp/(name+".pt")
        torch.save(dict(step=16000,cursor=384000,model_config=asdict(cfg),model=SRSAACER(cfg).state_dict()),ck)
        a=argparse.Namespace(output=temp,checkpoint=ck,step=16000,model=name,device="cpu",no_graphs=True)
        sweep=Sweep(a)
        x=rng.normal(size=(4,17,10)).astype("f")
        reference=rng.normal(size=(4,15,10)).astype("f")
        runner=Replay(sweep.net,False)
        for w in (3,11,15):
            y,err=score(x,reference,w,'cpu',runner)
            assert np.isfinite(y).all() and y.shape==x.shape and err<1e-5
            # Compare to independent event-isolated short windows without padding.
            stats=normalizer(reference.reshape(-1,10))
            for event,stop in [(0,0),(0,1),(1,10),(2,11),(3,16)]:
                sub=x[event,max(0,stop-w+1):stop+1]
                baseline=sweep.pred.window(sub,np.arange(len(sub)),stats,tasks="both")["root_logits"]
                np.testing.assert_allclose(y[event,stop],1/(1+np.exp(-baseline)),rtol=5e-5,atol=2e-5)
        probs,valid,n=sweep.pred.root(x[0],np.arange(17),2,10)
        assert n==1 and valid.all() and np.isfinite(probs).all()
        print(name,'fixture OK')

def test_archive():
    past=HERE/'references/rca'
    groups=read(past/'report.json')['rows']
    stored=read(past/'primary-selection-replay.json')['ranking']
    for item in stored:
        st=item["step"]
        rows=[row(r["suite"],r["panel"],r["count"],r["panel_sha256"],r["metrics"]) for r in groups if r["step"]==st]
        assert len(rows)==41 and abs(select(rows)-item['macro_MRR'])<1e-14
        for p in (past/f"step-{st:06d}"/"core").glob("*/summary.json"):
            verify_core(read(p.parent/"events.json"),next(iter(read(p)["ranking"].values())))
        for p in (past/f"step-{st:06d}"/"aerca").glob("*.json"):
            assert metrics(read(p))==next(r["metrics"] for r in rows if r['suite']=='AERCA' and r['panel']==p.stem)
    assert winners([dict(model="mr",step=i,selection_mrr=0.5) for i in reversed(STEPS)])["mr"]["step"]==16000
    print('Archived panel checks',len(stored)*41)

if __name__=="__main__":
    (HERE/'rca_assets').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HERE/'rca_assets') as temp:
        test_sweep(Path(temp))
    test_archive()
