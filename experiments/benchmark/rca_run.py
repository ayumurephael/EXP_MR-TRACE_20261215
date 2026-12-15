"""One checkpoint per process. All 41 RCA protocols, bound to frozen ledgers.

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$MODEL:$VENDOR python3 rca_run.py \
    --model mr --step 16000 --checkpoint /.../step-016000.pt --suite core
The default "all" also runs SLRCA, SPARCE and AERCA. No TSAD result is used.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

from rca_protocol import ARCH, STEPS, FIELDS, PANELS, SELECT, row, select

P = Path(os.environ.get("RESEARCH_PLATFORM","research-platform"))
SUITES = ("core","slrca","sparce","aerca")
EXT_HASH = dict(slrca="b42745ce7a7c35f8298a330f5381e83d2523c95341c271cd5a0ee65f701df03e",
                sparce="a240e643bba4be198320a7b51ea59196ec1ac0c2e46b6bd0594d8becbbe3b35b",
                aerca="a1e081f42888adb134fbb9504ee6bbc83202e6aebf1436a6ffce5d1f246feb20")


def sha(p):
    out=hashlib.sha256()
    with p.open("rb") as fp:
        for chunk in iter(lambda:fp.read(8*1024*1024),b""):
            out.update(chunk)
    return out.hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf8",dir=p.parent,delete=False) as fp:
        json.dump(obj,fp,allow_nan=False,ensure_ascii=False,indent=2)
    Path(fp.name).replace(p)


def check(actual,expected,label):
    if actual!=expected:
        raise ValueError(f"{label}: got {actual}, expected {expected}")


def verify_core(events,d):
    """Replay the registered candidate tie break without calling the scoring routine."""
    eligible=[e for e in events if "metrics" in e]
    check(len(set((e["recording"],e["event"]) for e in eligible)),d["events"],"unique events")
    check(len(eligible),d["events"],"events")
    reciprocal=[]
    for e in eligible:
        tie=lambda key: hashlib.sha256(f"{e['release']}|{e['recording']}|{key}".encode()).hexdigest()
        pairs=sorted(zip(e["candidates"],e["scores"],strict=True),key=lambda kv:(-kv[1],tie(kv[0])))
        rr=1/next(i for i,(key,_) in enumerate(pairs,1) if key in e["targets"])
        check(rr,e["metrics"]["MRR"],"event MRR")
        reciprocal.append(rr)
    if abs(statistics.fmean(reciprocal)-d["metrics"]["MRR"])>1e-14:
        raise ValueError("core MRR replay")


def load_adapter(suite):
    path=P/"code/extensions"/suite/("score.py" if suite=="slrca" else "evaluate.py")
    check(sha(path),EXT_HASH[suite],str(path))
    sys.path.insert(0,str(path.parent))
    try:
        spec=importlib.util.spec_from_file_location("trace_"+suite,path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module,path
    finally:
        sys.path.pop(0)


class Sweep:
    def __init__(self,args):
        import torch
        import shifted_attention as module
        from shifted_attention.evaluation.inference import Predictor
        self.args=args
        self.out=args.output.resolve()/args.model/str(args.step)
        self.out.mkdir(exist_ok=True,parents=True)
        if os.name=="posix":
            import fcntl
            self.lock=(self.out/".lock").open("a")
            fcntl.flock(self.lock,fcntl.LOCK_EX)
        ck=args.checkpoint.resolve(strict=True)
        state=torch.load(ck,map_location="meta",weights_only=False,mmap=True)
        check(state["step"],args.step,"step")
        check(state["cursor"],24*args.step,"training cursor")
        check(state["model_config"]["architecture_id"],ARCH[args.model],"architecture")
        del state
        package=Path(module.__file__).resolve().parent
        source={f.relative_to(package).as_posix():sha(f) for f in sorted(package.rglob("*.py"))}
        self.cksha=sha(ck)
        self.device=args.device
        self.identity=dict(step=args.step,model=args.model,architecture=ARCH[args.model],
                           checkpoint_sha256=self.cksha,
                           package_hash=hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest(),
                           panel_lock=sha(Path(__file__).with_name("rca_protocol.py")),scorers=EXT_HASH,
                           device=args.device)
        marker=self.out/"identity.json"
        if marker.exists():
            check(read(marker),self.identity,"stale evaluation")
        else:
            save(marker,self.identity)
        self.pred=Predictor(ck,args.device)
        check(self.pred.tsad_only,False,"missing localization head")
        self.net=self.pred.model
        check(self.net.config.architecture_id,ARCH[args.model],"loaded arch")
        self.path=self.out/"summary.json"
        self.rows=[]
        if self.path.exists():
            old=read(self.path)
            for k,v in self.identity.items():
                check(old[k],v,k)
            self.rows=old['rows']
        self.publish()

    def publish(self):
        chosen=select(self.rows)
        save(self.path,dict(**self.identity,selection_mrr=chosen,complete=len(self.rows)==len(PANELS),
                            rows=self.rows,expected=len(PANELS)))
        print("RCA",self.args.model,self.args.step,len(self.rows),"of",len(PANELS),
              "direct MRR",chosen,flush=True)

    def done(self,suite,panel):
        return any(r["suite"]==suite and r["panel"]==panel for r in self.rows)

    def add(self,suite,panel,n,digest,metrics,source):
        self.rows.append({**row(suite,panel,n,digest,metrics),
                          "source":source.relative_to(self.out).as_posix(),"summary_sha256":sha(source)})
        self.publish()

    def __call__(self,*args):
        return self.net(*args,tasks="rca")

    def core(self):
        from shifted_attention.evaluation.rca import score_record,aggregate
        for slug in (*SELECT,"msds"):
            if self.done('core',slug):
                continue
            ledger=P/'protocols/real'/(slug+'.json')
            digest=sha(ledger)
            check(digest,PANELS['core',slug][1],slug)
            events=[]
            for rec in read(ledger):
                window_rows,_=score_record(self.pred,P/"data/benchmarks",rec,None)
                events+=window_rows
            d=aggregate(events)
            item,=d["ranking"].values()
            verify_core(events,item)
            folder=self.out/"core"/slug
            save(folder/"events.json",events)
            dest=folder/"summary.json"
            save(dest,dict(**self.identity,ledger_sha256=digest,precision=self.pred.precision,
                           events_sha256=sha(folder/"events.json"),**d))
            self.add('core',slug,item["events"],digest,item["metrics"],dest)

    def slrca(self):
        import numpy as np
        from shifted_attention.evaluation.inference import normalizer
        scorer,_=load_adapter("slrca")
        base=P/"data/extended/slrca"
        files=sorted(base.rglob("protocol.json"))
        check(len(files),13,"SLRCA panel count")
        for manifest in files:
            panel=manifest.parent
            meta=read(manifest)
            tag=str(meta["generation_seed"]) if len(panel.relative_to(base).parts)>1 else "fixed"
            slug=meta["dataset"]+"-"+tag
            if self.done('SLRCA',slug):
                continue
            check(sha(manifest),PANELS['SLRCA',slug][1],slug)
            for name,h in meta['files'].items():
                check(sha(panel/name),h,name)
            pred=self.out/"predictions/slrca"/slug/"scores.npz"
            pred.parent.mkdir(exist_ok=True,parents=True)
            with np.load(panel/"normal.npz",allow_pickle=False) as data:
                stats=normalizer(np.concatenate([data[k] for k in sorted(data.files) if k.startswith("train_")]))
            with np.load(panel/"events.npz",allow_pickle=False) as e:
                scores=scorer.checkpoint_scores(self,self.device,e["x"],e["time"],meta["history"],
                                               "prefix-max",stats,64)
                np.savez_compressed(pred,scores=scores,event_id=e["event_id"],columns=np.asarray(meta["columns"]))
            folder=self.out/"slrca"/slug
            result=scorer.score(panel,"direct",folder,source=pred)
            self.add('SLRCA',slug,meta["counts"]["eligible"],result["panel_sha256"],
                     result["results"]["direct"]["metrics"],folder/"scores.json")

    def sparce(self):
        import numpy as np
        import torch
        if all(self.done("SPARCE",p) for p in ("MSDS","SMD")):
            return
        adapter,path=load_adapter("sparce")
        base=P/"data/extended/sparce"
        manifest=base/"manifest.json"
        digest=sha(manifest)
        check(digest,PANELS['SPARCE','MSDS'][1],"SPARCE panel")
        class Reader(adapter.Model):
            def __init__(reader):
                reader.model=self
                reader.batch=8
                reader.device=torch.device(self.device)
        reader=Reader()
        pred=self.out/"predictions/sparce"
        for rec in read(manifest)["records"]:
            src=base/rec["data"]
            check(sha(src),rec["sha256"],str(src))
            dest=pred/rec["dataset"]/(rec["recording"]+".npz")
            dest.parent.mkdir(exist_ok=True,parents=True)
            with np.load(src,allow_pickle=False) as d:
                scores=reader((d["x"].astype(np.float64)-d["center"])/d["scale"],d["time"])
                np.savez_compressed(dest,scores=scores,starts=d["starts"],
                                    columns=np.asarray(rec["columns"]),manifest_sha256=digest)
        folder=self.out/"sparce"
        subprocess.run([sys.executable,str(path),"--panel",str(base),"--scores",str(pred),
                        "--score-id",self.cksha,"--output",str(folder)],cwd=path.parent,check=True)
        source=folder/"summary.json"
        d=read(source)
        check(d["identity"]["source"],self.cksha,"SPARCE origin")
        for slug,r in d["heldout_results"].items():
            if not self.done("SPARCE",slug):
                self.add("SPARCE",slug,r["eligible_events"],d["panel_sha256"],
                         {k:v['mean'] for k,v in r["metrics"].items()},source)

    def aerca(self):
        from rca_endpoints import evaluate
        try:
            evaluate(self,load_adapter("aerca")[1])
        except (RuntimeError,ArithmeticError,AssertionError,ValueError) as e:
            if self.args.no_graphs:raise
            import torch,gc
            print("Retry with exact eager AERCA",repr(e),flush=True)
            self.args.no_graphs=True
            gc.collect()
            torch.cuda.empty_cache()
            evaluate(self,load_adapter("aerca")[1])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model",choices=ARCH,required=True)
    cli.add_argument("--step",type=int,choices=STEPS,required=True)
    cli.add_argument("--checkpoint",type=Path,required=True)
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--suite",choices=("all",*SUITES),default="all")
    cli.add_argument("--output",type=Path,default=Path.cwd()/"rca")
    cli.add_argument("--no-graphs",action="store_true")
    args=cli.parse_args()
    if os.environ.get("RCA_CAP") and args.device.startswith('cuda'):
        import torch
        torch.cuda.set_per_process_memory_fraction(float(os.environ["RCA_CAP"]),0)
    sweep=Sweep(args)
    for suite in SUITES if args.suite=="all" else [args.suite]:
        started=time.monotonic()
        getattr(sweep,suite)()
        selected={r['panel'] for r in sweep.rows if r['suite'].lower()==suite}
        check(selected,{p for s,p in PANELS if s.lower()==suite},suite)
        print(f"{suite} complete, {time.monotonic()-started:.2f}s",flush=True)

if __name__=="__main__":
    main()
