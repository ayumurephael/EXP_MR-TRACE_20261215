"""Compare real one-head CUDA inference with the dump, and replay selected rules on all 180 files."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib
import numpy as np
from base import HERE, read, emit, sha
from fine_predict import packets, score
from fusion_ops import DIMS

rules = [("joint:mean/logit:l4", False), ("robust:logtrim:level8", False),
         ("robust:ptrim:level8", True), ("solo:mean", True)]


def check_one(row):
    from fusion_eval import grade, loadpack
    from vusgrid import grade_many
    f = Path(row["file"]).stem + ".json"
    a = loadpack("eva", "raw", row)
    h = loadpack("eva", "increment", row)
    s = {k: score(a, h, row["n"], k, flag) for k, flag in rules}
    y, w = grade.observed(row)
    result = grade_many(y, s, w)
    d = read(HERE / "fine15/eva" / f)
    e = read(HERE / "fine15/replay-eva" / f)["scores"]["matched"]
    target = [d["joint"]["mean/logit"]["l4"], d["robust"]["logtrim"]["level8"], e["ptrim8"], e["mean"]]
    error = max(abs(result[k] - v) for (k, _), v in zip(rules, target))
    assert error < 1e-9, (f, error)
    return dict(file=row["file"], error=error, scores=result, digests={
        k: hashlib.sha256(s[k].tobytes()).hexdigest() for k in s})


def probe():
    import torch
    from base import observations
    from branch_dump import BranchReader, W, META
    from detector import block_view
    from neural50 import _grid
    torch.cuda.set_per_process_memory_fraction(.075)
    assert sha(W) == META["weights"]
    reader = BranchReader(W, "mr")
    errors = []
    with torch.inference_mode():
        for fid, n in [("023", 2591), ("040", 2048), ("120", 183)]:
            row = next(r for r in read("dev.json") if r["file"].startswith(fid + "_"))
            x = observations(row)[:n]
            a, h = packets(reader.net, x)
            for d in DIMS:
                for sta, u in [(a, block_view(x, d)[0]), (h, _grid(x, d, "increment")[0])]:
                    full = reader.windows(u)[..., 0]
                    err = float(np.max(np.abs(full - sta["w" + str(d)][..., 0])))
                    errors.append(dict(dev=fid, length=n, view="raw" if sta is a else "increment", scale=d, error=err))
                    assert err <= 1e-6, (fid, n, d, err)
    return errors


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as ex:
        data = list(ex.map(check_one, read("eva.json")))
    print("cache verification done", len(data), max(x["error"] for x in data), flush=True)
    tests = probe()
    print("single-head CUDA verification", len(tests), max(x["error"] for x in tests), flush=True)
    emit("fine15/reader_check.json", dict(rules=rules, rows=data, probes=tests,
        sha={p:sha(p) for p in ("fine_predict.py","fine_reader_check.py")}))
