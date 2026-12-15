"""Audit the highest Eva mean of the completed joint grid.

    python -B fusion_joint_check.py --workers 7 --official 8

This is retrospective analysis of one global rule. The winner is deliberately
not written to the independently selected dev policy. The sole output of this
wrapper is fusion51/joint-verified.json. fusion_check.run additionally writes
its usual per-file metric audit to fusion51/check-joint-<...>.json.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime
import hashlib
import time
from pathlib import Path

import fusion_check as check
from base import HERE, emit, np, read, sha, taskdir

D = check.D
SIZES = {"dev": 12, "eva": 180}


def require(cond, message):
    if not cond:
        raise ValueError(message)


def _inventory():
    audit = read(HERE / "disjoint.json")
    files = {}
    for split, count in SIZES.items():
        rows = read(HERE / (split + ".json"))
        names = sorted(r["file"] for r in rows)
        require(len(names) == len(set(names)) == count, split)
        require(all(audit[r["file"]][0] == r["source_sha"] for r in rows), split)
        files[split] = {
            f: (D / "scores" / "joint" / split / (Path(f).stem + ".json"), audit[f][2])
            for f in names
        }
    dev, eva = ({audit[f][1] for f in files[s]} for s in ("dev", "eva"))
    require(not dev.intersection(eva), "dev overlaps Eva")
    return files


def _wait(files, poll):
    previous = None
    while True:
        state = {s: sum(p.is_file() for p, _ in records.values())
                 for s, records in files.items()}
        if state != previous:
            print("waiting for joint receipts", state, flush=True)
            previous = state
        if state == SIZES and (D / "joint.json").is_file():
            return
        time.sleep(poll)


def _winner(files):
    joint = read(D / "joint.json")
    parent = read(D / "plan.json")
    outer = parent["outer"]
    pairs = read(D / "added.json")["pairs"]
    require(joint["stage"] == "joint" and joint["parent"] == parent["sign"]
            and joint["outer"] == outer and joint["pairs"] == pairs, "joint manifest")
    # Match fusion_summary.specs('joint') and its stable argmax exactly.
    groups = [a + "/" + b for a in outer for b in outer]
    keys = [(g, op) for g in groups for op in pairs]
    require(len(keys) == joint["cells"] == 3328, "wrong grid size")
    matrix = np.empty((SIZES["eva"], len(keys)), dtype=np.float64)
    for split, records in files.items():
        for j, (name, (path, source)) in enumerate(records.items()):
            r = read(path)
            require((r["file"], r["source"], r["sign"]) == (name, source, joint["sign"]), path)
            grid = r["data"]["joint"]
            require(set(grid) == set(groups) and
                    all(set(v) == set(pairs) for v in grid.values()), path)
            scores = np.array([grid[g][op] for g, op in keys], dtype=np.float64)
            require(np.isfinite(scores).all() and scores.min() >= 0 and
                    scores.max() <= 1.000001, path)
            if split == "eva":
                matrix[j] = scores
    means = [float(matrix[:, i].mean()) for i in range(len(keys))]
    i = max(range(len(keys)), key=means.__getitem__)
    group, op = keys[i]
    return "joint/" + group + "/" + op, means[i], joint["sign"]


def _diagnose(job):
    import a100  # Configure assets in forked and spawned processes.
    from fusion_eval import grade, health, masks

    row, key, previous = job
    _, left, right, op = check.spec(key)
    fn = row["file"]
    score = check._combine(check._outer(check._raw(row), left),
                           check._delta(row, right), op)
    require(hashlib.sha256(score.tobytes()).hexdigest() == previous["score_sha256"], fn)
    y, w = grade.observed(row)
    require(w == previous["period"] and len(y) == previous["n"], fn)
    y = y.astype(bool)
    regions = masks(y)
    seed = int.from_bytes(hashlib.sha256(fn.encode()).digest()[:8], "big")
    tie = np.random.Generator(np.random.PCG64(seed)).permutation(len(y))
    raw = health(score, y, regions, tie)
    counts = [int(regions[0].sum()), int(regions[1].sum()), len(regions[2])]
    return dict(file=fn, counts=counts, hits=raw)


def _aggregate(rows):
    require(len(rows) == len({r["file"] for r in rows}) == 180, "incomplete health panel")
    counts = np.sum([r["counts"] for r in rows], axis=0, dtype=np.int64)
    require(counts.tolist() == [133717, 432109, 287], "health support differs from grid")
    hits = np.sum([r["hits"] for r in rows], axis=0, dtype=np.int64)
    require(hits.shape == (6,) and (hits >= 0).all() and
            (hits <= np.tile(counts, 2)).all(), "invalid health counts")
    den = [counts[0], counts[1], 1, counts[0], counts[1], 1]
    return counts.tolist(), hits.tolist(), (hits / den).tolist()


def run(workers=7, official=8, poll=20):
    require(1 <= workers <= 8 and 0 <= official <= 180 and poll >= 1, "invalid options")
    files = _inventory()
    _wait(files, poll)
    key, expected, sign = _winner(files)
    print("retrospective best fixed rule", key, expected, flush=True)
    check.run(key=key, workers=workers, official=official)
    receipt = D / ("check-" + key.replace("/", "-") + ".json")
    verified = read(receipt)
    require(verified["ok"] and verified["done"] and verified["key"] == key
            and verified["sign"] == sign and verified["n"] == 180
            and verified["official_n"] == official
            and abs(verified["mean"] - expected) <= check.TOL
            and abs(verified["expected"] - expected) <= 1e-12, "full mean did not verify")
    records = {r["file"]: r for r in verified["rows"]}
    release = read(taskdir("mr", 22000) / "summary.json")["series"]
    jobs = [(row, key, records[row["file"]]) for row in sorted(release, key=lambda r: -r["n"])]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_diagnose, jobs))
    counts, hits, diag = _aggregate(results)
    summary = {k: v for k, v in verified.items() if k != "rows"}
    summary.update(selection="retrospective Eva file-macro maximum, one fixed rule",
                   candidates=3328, selected_mean=expected, counts=counts, hits=hits, diag=diag,
                   diag_order=["1% middle", "1% short", "1% event detected but middle empty",
                               "5% middle", "5% short", "5% event detected but middle empty"],
                   metric_receipt=receipt.name, metric_receipt_sha256=sha(receipt),
                   health_sha256=sha(HERE / "fusion_joint_check.py"),
                   updated=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   rows=sorted(results, key=lambda r: r["file"]))
    emit(D / "joint-verified.json", summary)
    print("joint verified", key, summary["mean"], diag, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--official", type=int, default=8)
    parser.add_argument("--poll", type=int, default=20)
    args = parser.parse_args()
    run(args.workers, args.official, args.poll)
