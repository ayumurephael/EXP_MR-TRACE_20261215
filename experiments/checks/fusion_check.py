"""CPU cross-check. No network, GPU inference, fitting, or vusgrid scorer.

    python -B fusion_check.py
    python -B fusion_check.py pair/trim/l4 --official 180 --workers 8
    python -B fusion_check.py joint/trim/mean/l4

All 180 use the independent metric_tiles implementation with the upstream
basic_metricor geometry. The lowest-cost N also use the unmodified upstream
RangeAUC_volume_opt directly. No file selection affects the reported means.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from base import HERE, emit, read, sha, taskdir
import fusion_ops as ops
import fusion_pair as fp
from metric_tiles import volume

D = HERE / "fusion51"
DEFAULT = "pair/trim/l4"
TOL = 1e-9


def spec(key):
    parts = key.split("/")
    if parts[0] == "pair" and len(parts) == 3:
        stage, left, op = parts
        right = "mean"
    elif parts[0] == "joint" and len(parts) == 4:
        stage, left, right, op = parts
    else:
        raise ValueError("Use pair/<raw>/<rule> or joint/<raw>/<increment>/<rule>")
    if left not in ops.OUTER or right not in ops.OUTER or op not in fp.PAIRS:
        raise ValueError("Unknown outer operator or two-branch rule: " + key)
    return stage, left, right, op


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _raw(row):
    """Rebuild the six physical grids directly from the original MR-22k cache."""
    n = row["n"]
    f = taskdir("mr", 22000) / "scores" / (Path(row["file"]).stem + ".npz")
    with np.load(f, allow_pickle=False) as data:
        _require(str(data["source"]) == row["source_sha"] and
                 str(data["checkpoint"]) == row["checkpoint_sha256"] and
                 int(data["step"]) == 22000 and str(data["model"]) == "mr", f)
        times = np.arange(n)
        z = []
        for d in (1, 2, 4, 8, 16, 32):
            first = np.arange(0, n, d)
            center = (first + np.minimum(first + d, n) - 1) / 2
            z.append(np.interp(times, center, data["z" + str(d)]))
        baseline = data["score"]
        _require(hashlib.sha256(baseline.tobytes()).hexdigest() == row["score_sha256"], f)
        np.testing.assert_array_equal(sum(np.logaddexp(0., a) for a in z) / 6, baseline)
    return np.stack(z)


def _outer(z, key):
    if key == "trim":
        # Retain the sorted order of summation: ties in a time series matter.
        s = np.sort(np.logaddexp(0., z), axis=0)
        return (s[1] + s[2] + s[3] + s[4]) / 4
    return ops.pool(z, [key])[key]


def _delta(row, key):
    stem = Path(row["file"]).stem
    baseline = np.load(HERE / "analysis50/eva_gpu/increment" / (stem + ".npy"),
                       allow_pickle=False)
    _require(baseline.shape == (row["n"],) and np.isfinite(baseline).all(), stem)
    if key == "mean":
        return baseline
    with np.load(D / "raw/eva/increment" / (stem + ".npz"), allow_pickle=False) as data:
        _require(str(data["source"]) == row["source_sha"] and
                 str(data["checkpoint"]) == row["checkpoint_sha256"] and
                 str(data["view"]) == "increment" and str(data["filename"]) == row["file"]
                 and float(data["error"]) <= 1e-6, stem)
        z = ops.aligned(data, row["n"], "increment", "mean")
    np.testing.assert_allclose(_outer(z, "mean"), baseline, atol=1e-6, rtol=0.)
    return _outer(z, key)


def _combine(raw, delta, op):
    if op == "l4":
        # Cross-check the ranking and quartic rule without the production rank code.
        x = (rankdata(raw, method="average") - .5) / len(raw)
        y = (rankdata(delta, method="average") - .5) / len(delta)
        return np.sqrt(np.sqrt((x**4 + y**4) / 2.))
    return fp.combine(raw, delta)[op]


def _one(row, key, sign, direct):
    import a100  # Also set up local assets under multiprocessing spawn/forkserver.
    from grade import observed
    from TSB_AD.evaluation.basic_metrics import basic_metricor

    stage, left, right, op = spec(key)
    file = row["file"]
    stem = Path(file).stem
    target = D / "scores" / stage / "eva" / (stem + ".json")
    receipt = read(target)
    _require(receipt["file"] == file and receipt["sign"] == sign, target)
    group = left if stage == "pair" else left + "/" + right
    expected = float(receipt["data"][stage][group][op])
    raw = _outer(_raw(row), left)
    score = _combine(raw, _delta(row, right), op)
    _require(score.shape == (row["n"],) and np.isfinite(score).all(), file)
    y, w = observed(row)
    _require(w == row["period"] and len(y) == len(score), file)
    fast = float(volume(basic_metricor(), y, score, w, thre=250)[-1])
    rec = dict(file=file, n=len(y), period=int(w), expected=expected, actual=fast,
               abs_error=abs(fast-expected), score_sha256=hashlib.sha256(score.tobytes()).hexdigest(),
               receipt_sha256=sha(target))
    if direct:
        upstream = float(basic_metricor().RangeAUC_volume_opt(y, score, w, thre=250)[-1])
        rec.update(official=upstream, official_abs=abs(upstream-expected),
                   official_vs_tiles=abs(upstream-fast))
    for a in [expected, fast] + ([upstream] if direct else []):
        _require(0 <= a <= 1+TOL, (file, a))
    return rec


def _report(common, results, errors):
    rows = sorted(results, key=lambda item: item["file"])
    direct = [x for x in rows if "official" in x]
    worst = max((x["abs_error"] for x in rows), default=None)
    official = max((x["official_abs"] for x in direct), default=None)
    parity = max((x["official_vs_tiles"] for x in direct), default=None)
    done = len(rows) == 180 and len(direct) == common["official_target"]
    ok = done and not errors and max(worst, official or 0., parity or 0.) <= TOL
    return dict(**common, updated=datetime.now(timezone.utc).isoformat(), n=len(rows),
                done=done, ok=ok, errors=errors, max_abs=worst, official_n=len(direct),
                official_max_abs=official, official_vs_tiles_max_abs=parity,
                mean=float(np.mean([x["actual"] for x in rows])) if done else None,
                expected=float(np.mean([x["expected"] for x in rows])) if done else None,
                rows=rows)


def run(key=DEFAULT, workers=7, official=8):
    # Importing a100 first configures the pinned TSB asset path.
    import a100
    import grade
    import TSB_AD.evaluation.basic_metrics as metrics

    _require(1 <= workers <= 8 and 0 <= official <= 180, "invalid worker or official count")
    _require(metrics.basic_metricor.RangeAUC_volume_opt.__module__ == metrics.__name__,
             "official metric has been replaced")
    stage = spec(key)[0]
    parent = read(D / "plan.json")
    plan = read(D / ("added.json" if stage == "pair" else "joint.json"))
    body = {k: v for k, v in plan.items() if k not in ("time", "sign")}
    _require(hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() == plan["sign"]
             and plan["parent"] == parent["sign"], "fusion plan mismatch")
    for doc in (plan, parent):
        for name, digest in doc["sha"].items():
            _require(sha(HERE / name) == digest, "changed source: " + name)
    release = read(taskdir("mr", 22000) / "summary.json")
    _require(release["step"] == 22000 and release["model"] == "mr"
             and release["checkpoint_sha256"] == parent["checkpoint"], "wrong checkpoint")
    rows = release["series"]
    expected = {r["file"]: r for r in read(HERE / "eva.json")}
    _require(len(rows) == len(expected) == 180 and {r["file"] for r in rows} == set(expected),
             "wrong Eva split")
    for r in rows:
        _require(all(r[k] == v for k, v in expected[r["file"]].items()) and
                 r["checkpoint_sha256"] == parent["checkpoint"], r["file"])
    rows = sorted(rows, key=lambda r: (r["n"]*(r["period"]+1), r["file"]))
    common = dict(key=key, sign=plan["sign"], checkpoint=parent["checkpoint"], target=180,
                  official_target=official, tol=TOL, workers=workers, split="TSB-AD-M Eva",
                  metric="VUS-PR", thresholds=250, evaluator="metric_tiles.volume",
                  direct_method="TSB_AD.evaluation.basic_metrics.basic_metricor.RangeAUC_volume_opt",
                  direct_order="ascending length*(period+1), filename",
                  official_code_sha=sha(Path(metrics.__file__)),
                  checksums={f: sha(HERE/f) for f in
                             ("fusion_check.py", "metric_tiles.py", "grade.py", "eva.json")})
    out = D / ("check.json" if key == DEFAULT else "check-" + key.replace("/", "-") + ".json")
    results, errors = [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(_one, row, key, plan["sign"], i < official): row["file"]
                for i, row in enumerate(rows)}
        for job in as_completed(jobs):
            try:
                results.append(job.result())
            except Exception as exc:
                errors[jobs[job]] = repr(exc)
                print("error", jobs[job], repr(exc), flush=True)
            completed = len(results) + len(errors)
            if completed == 1 or completed % 10 == 0:
                status = _report(common, results, errors)
                emit(out, status)
                print(key, status["n"], "max_abs", status["max_abs"],
                      "official_n", status["official_n"], "official_max_abs",
                      status["official_max_abs"], "errors", len(errors), flush=True)
    if not status["ok"]:
        raise RuntimeError(f"validation failed, see {out}")
    print("verified", status["n"], "mean", status["mean"], "file", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", nargs="?", default=DEFAULT)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--official", type=int, default=8)
    args = parser.parse_args()
    run(args.key, args.workers, args.official)
