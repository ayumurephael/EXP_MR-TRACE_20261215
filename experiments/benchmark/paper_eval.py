"""TRACE on the 68 TimeRCD Table 1 multivariate suffixes.

Pass --predict-only for the blind scoring stage and --score-only for the CPU
metric stage. Without either flag the two stages run in order. Raw observations
are sliced at the registered prefix before *any* pooling or windowing. Labels
and author predictions have no path to either model.
"""
import argparse
from collections import Counter
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
if not hasattr(torch,"get_autocast_dtype"):
    _amp_enabled=torch.is_autocast_enabled
    torch.is_autocast_enabled=lambda device="cuda": _amp_enabled() if device=="cuda" else torch.is_autocast_cpu_enabled()
    torch.get_autocast_dtype=lambda device: torch.get_autocast_gpu_dtype() if device=="cuda" else torch.get_autocast_cpu_dtype()

from base import DATA, HERE, ARCH, MR, sha, emit, read
from shifted_attention.evaluation import tsad
from shifted_attention.evaluation.assets import TIMERCD_REV

ASSETS = HERE / "paper_assets"
EXPECTED = {"MSL":16, "PSM":1, "SMAP":27, "SMD":22, "SWaT":2}
PROTOCOL = "timercd-M-suffix-six-softplus-v1"
SCALES = [1,2,4,8,16,32]


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def catalogue(data):
    rows = read(ASSETS/"registry.json")
    files = {p.name for p in tsad.inventory(data, "M", True)}
    require(len(rows)==len(files)==68 and {r["file"] for r in rows}==files,"TimeRCD inventory mismatch")
    require(Counter(r["dataset"] for r in rows)==EXPECTED, "Unexpected dataset sizes")
    for row in rows:
        require(tsad.file_info(row["file"])==(row["dataset"],row["start"]),row["file"])
        require(row["retained_rows"]-row["start"]==row["n"],row["file"])
    return sorted(rows,key=lambda r:(r["dataset"],-r["n"],r["file"]))


def identity(checkpoint, device):
    # Use a memory-mapped metadata read on the trusted, full training snapshot.
    state = torch.load(str(checkpoint),map_location="cpu",weights_only=False,mmap=True)
    step = state["step"]
    attr = state["model_config"]["architecture_id"]
    key = {v:k for k,v in ARCH.items()}[attr]
    require(step in range(16000,24001,1000),step)
    require(checkpoint.name==f"step-{step:06d}.pt","Step mismatch")
    require(state["model_config"]["stream_width"]==256 and state["model_config"]["acer_iterations"]==3,attr)
    return dict(architecture_id=attr,model=key,step=step,checkpoint_sha256=sha(checkpoint),
                protocol=PROTOCOL,metric_commit=TIMERCD_REV,metric_engine="fast",metric_calculation="same fast grids, vectorized",
                implementation=MR,detector_sha256=sha(HERE/"detector.py"),registry_sha256=sha(ASSETS/"registry.json"),
                input="retained suffix only",normalization="within each window, median/IQR",width=2048,stride=512,
                outer_scales=SCALES,aggregation="mean logits per view, center interpolation, mean Softplus",
                device=device)


def arrays(row, data, scoring):
    src = data/"TSB-AD-M"/row["file"]
    require(sha(src)==row["source_sha256"],src)
    frame = pd.read_csv(src) if scoring else pd.read_csv(src,usecols=lambda col: col!="Label")
    require(len(frame)==row["original_rows"],src)
    # Identical retained rows are required before and after revealing the labels.
    frame = frame.dropna()
    require(len(frame)==row["retained_rows"],src)
    x = frame.drop(columns=["Label"]) if scoring else frame
    x = x.to_numpy(dtype=np.float32)
    require(np.isfinite(x).all(),src)
    if not scoring:
        return x[row["start"]:]
    label = frame["Label"].to_numpy()[row["start"]:]
    require(set(np.unique(label))=={0,1} and len(label)==row["n"] and label.sum()==row["positive_points"],src)
    return x,label.astype(np.int64)


def paths(out,row):
    stem = Path(row["file"]).stem
    return out/"scores"/(stem+".npy"),out/"predictions"/(stem+".json"),out/"metrics"/(stem+".json")


def valid(path,record,row,meta):
    return (record.get("identity")==meta and record.get("source_sha256")==row["source_sha256"]
            and record.get("file")==row["file"] and record.get("n")==row["n"] and path.is_file()
            and record["score_sha256"]==sha(path))


def predict(args,rows,meta):
    from shifted_attention.evaluation.inference import Predictor
    if args.device=="cuda":
        from detector import Reader, fusion
        torch.cuda.set_per_process_memory_fraction(min(.9,args.limit_gib*2**30/torch.cuda.get_device_properties(0).total_memory))
        model = Reader(args.checkpoint,meta["model"])
        require(model.sha==meta["checkpoint_sha256"],"Updated snapshot")
        def infer(x):
            return fusion(len(x),model.infer(x))
    else:
        model = Predictor(args.checkpoint,"cpu")
        def infer(x):
            return model.outer_scores(x,grid="six")[0]
    for i,row in enumerate(rows,1):
        path,rx,_ = paths(args.output,row)
        if rx.exists() and valid(path,read(rx),row,meta):
            continue
        x = arrays(row,args.data,False)
        tick = time.perf_counter()
        scores = infer(x)
        elapsed = time.perf_counter()-tick
        require(scores.shape==(row["n"],) and np.isfinite(scores).all() and (scores>=0).all(),path)
        emit(path,scores)
        emit(rx,dict(identity=meta,file=row["file"],n=len(x),source_sha256=row["source_sha256"],
                     score_sha256=sha(path),seconds=elapsed,channels=x.shape[1]))
        print("paper-predict",i,len(rows),row["file"],round(elapsed,2),flush=True)
    emit(args.output/"predicted.json",dict(identity=meta,count=len(rows),complete=True))
    del model
    if args.device=="cuda":
        torch.cuda.empty_cache()


def backend(data):
    import intervals,metric_tiles,paper_f1
    # All three implementations match the legacy scorer used on the 68 suffixes.
    period,grade = tsad.backend(data,True,"fast")
    metric_tiles.install(True)
    intervals.install(True)
    paper_f1.install()
    return period,grade


def collect(records,meta):
    require(len(records)==68 and len({r["file"] for r in records})==68,"Incomplete result")
    require(Counter(r["dataset"] for r in records)==EXPECTED,"Unexpected dataset counts")
    for r in records:
        require(set(r["metrics"])==set(tsad.TIME_METRICS) and np.isfinite(list(r["metrics"].values())).all(),r["file"])
    agg = tsad.summarize(records)
    files = {r["file"]:dict(path=r["path"],vus_pr=r["metrics"]["VUS-PR"],sha256=r["score_sha256"]) for r in records}
    return dict(**meta,complete=True,count=len(records),files=files,
                dataset={k:agg["dataset"]["M-"+k] for k in EXPECTED},
                dataset_equal=agg["dataset_equal"],file_macro=agg["split_series_weighted"]["M"],
                series=records)


def score(args,rows,meta):
    out = args.output
    require(read(out/"predicted.json")==dict(identity=meta,count=68,complete=True),"Prediction stage not completed")
    period,grade = backend(args.data)
    scorer_hashes = {f:sha(f) for f in ("intervals.py","metric_tiles.py","paper_f1.py")}
    scored = []
    for i,row in enumerate(rows,1):
        path,rx,metric = paths(out,row)
        record = read(rx)
        require(valid(path,record,row,meta),path)
        cached = read(metric) if metric.exists() else None
        if cached and cached["prediction"]==record and cached["scorer"]==scorer_hashes:
            result=cached["result"]
        else:
            x,y = arrays(row,args.data,True)
            q = int(period(x,rank=1))  # The authors pass all retained channels, before slicing.
            require(q==row["period"],row["file"])
            s = np.load(path,allow_pickle=False)
            require(s.shape==y.shape and np.isfinite(s).all(),path)
            started = time.perf_counter()
            metrics = {k:float(v) for k,v in grade(y,s,q).items()}
            require(set(metrics)==set(tsad.TIME_METRICS) and np.isfinite(list(metrics.values())).all(),path)
            result = dict(file=row["file"],dataset=row["dataset"],split="M",n=len(y),period=q,
                          start_row_retained=row["start"],retained_rows=row["retained_rows"],
                          positive_rows=int(y.sum()),source_sha256=row["source_sha256"],score_sha256=record["score_sha256"],
                          metric_seconds=time.perf_counter()-started,path=path.relative_to(out).as_posix(),metrics=metrics)
            emit(metric,dict(prediction=record,scorer=scorer_hashes,result=result))
            print("paper-score",i,len(rows),row["file"],round(metrics["VUS-PR"]*100,4),flush=True)
        scored.append(result)
    summary = collect(scored,meta)
    summary["metric_implementation_sha256"] = scorer_hashes
    emit(out/"summary.json",summary)
    print("paper-complete",meta["model"],meta["step"],summary["dataset_equal"]["metrics"],flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda",help="prediction device, including for --score-only metadata")
    p.add_argument("--limit-gib",type=float,default=5)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--predict-only",action="store_true")
    group.add_argument("--score-only",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1)
    rows=catalogue(args.data)
    meta=identity(args.checkpoint,args.device)
    if not args.score_only:
        predict(args,rows,meta)
    if not args.predict_only:
        score(args,rows,meta)


if __name__=="__main__":
    main()
