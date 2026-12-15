"""Rebuild the fine-only comparison from published file-level VUS-PR receipts.
Use experiments/run.py fine_tables [--out DIR]. Only NumPy is required.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def unpack(row):
    data = {"solo:" + k: v for k, v in row["solo"].items()}
    for family in ("joint", "robust"):
        for first, group in row[family].items():
            for second, value in group.items():
                data[f"{family}:{first}:{second}"] = value
    return data


def select_on_dev(dev, src, reference):
    gain = dev - reference[:, None]
    micro = gain.mean(0)
    macro = np.mean([gain[src == s].mean(0) for s in np.unique(src)], axis=0)
    worst = np.min([gain[src != s].mean(0) for s in np.unique(src)], axis=0)
    criteria = np.minimum(micro, macro), worst, micro, macro
    j = max(range(dev.shape[1]), key=lambda i: tuple(x[i] for x in criteria))
    return j, [float(x[j]) for x in criteria]


def collect(split, names, manifest):
    files = sorted(r["file"] for r in read(split + ".json"))
    folder = Path("fine15")
    rows, cal, ref = [], [], []
    deviation = 0
    source_map = read("disjoint.json")
    for fn in files:
        leaf = Path(fn).stem + ".json"
        row = read(folder / split / leaf)
        a, b = (read(folder / (stem + split) / leaf) for stem in ("replay-", "calibration-"))
        assert fn == row["file"] == a["file"] == b["file"]
        assert row["source"] == source_map[fn][2] == a["source"] == b["source"]
        assert row["sign"] == manifest["sign"]
        assert a["checkpoint"] == b["checkpoint"] == manifest["checkpoint"]
        assert a["diag"] == b["diag"] and a["counts"] == b["counts"]
        for key, ops in a["scores"].items():
            for op, score in ops.items():
                deviation = max(deviation, abs(score - b["scores"][key][op]))
        assert deviation < 1e-9
        q = read(Path("fusion51/scores/pair") / split / leaf)
        ref.append(q["data"]["pair"]["mean"]["rms"])
        rows.append(row)
        cal.append(a)
    packed = [unpack(row) for row in rows]
    expected = set(names)
    assert all(set(v) == expected for v in packed)
    data = np.array([[v[key] for key in names] for v in packed])
    assert np.isfinite(data).all() and np.all((0 <= data) & (data <= 1))
    return rows, cal, data, np.array([r["source"] for r in rows]), np.array(ref), deviation


def cluster_interval(x, groups):
    """Paired resample of observation/label clusters with all duplicates retained."""
    size = np.bincount(groups)
    sums = np.bincount(groups, weights=x)
    rng = np.random.default_rng(17)
    ix = rng.integers(0, len(size), size=(10000, len(size)))
    delta = sums[ix].sum(1) / size[ix].sum(1)
    return np.quantile(delta, [0.025, 0.975]).tolist()


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    m = read("fine15/manifest.json")
    names = ["solo:" + k for k in m["external"]]
    names += [f"joint:{l}/{h}:{p}" for l in m["external"] for h in m["external"] for p in m["pair"]]
    names += [f"robust:{r}:{b}" for r in m["robust"] for b in m["blend"]]
    assert len(names) == len(set(names)) == m["cells"] == 3632
    signature = {k: v for k, v in m.items() if k not in ("sign", "time")}
    assert hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest() == m["sign"]
    drows, _, dev, ds, dr, err_dev = collect("dev", names, m)
    chosen, criteria = select_on_dev(dev, ds, dr)
    rows, cal, data, src, ref, err_eva = collect("eva", names, m)
    files = [row["file"] for row in rows]
    assert not set(files).intersection(row["file"] for row in drows)
    assert len(dev) == 12 and len(data) == 180 and len(set(files)) == 180
    ex = src == "Exathlon"
    ids = {r["file"]: r["matrix"] + r["label"] for r in read("persistence.json")["records"]}
    _, keep, group = np.unique([ids[f] for f in files], return_index=True, return_inverse=True)
    assert len(keep) == 164 and ex.sum() == 25
    group = group.reshape(-1)
    totals = np.sum([r["counts"] for r in cal], 0)
    assert np.all(totals > 0)
    legacy = read("fusion51/status.json")
    old = legacy["results"]
    saved = read("fine15/verified.json")
    base = np.array([c["scores"]["native"]["mean"] for c in cal])
    assert abs(base.mean() - old["raw|mean|mean"]["mean"]) < 1e-10
    assert abs(ref.mean() - old["pair|mean|rms"]["mean"]) < 1e-10
    assert len(old) == 6280
    means = data.mean(0)
    best = int(means.argmax())
    top = [max((i for i, k in enumerate(names) if k.startswith(t)), key=lambda j: means[j])
           for t in ("solo:", "joint:", "robust:")]
    ranked = []
    for j, name in enumerate(names):
        x = data[:, j]
        ranked.append(dict(key=name, dev=dev[:, j].mean(), mean=means[j],
                           diff_native=means[j] - base.mean(), ex=x[ex].mean(), rest=x[~ex].mean(),
                           unique=x[keep].mean(), selected=int(j == chosen),
                           win=int((x > base + 1e-10).sum()), loss=int((x < base - 1e-10).sum())))
    save(out / "fine_grid.csv", sorted(ranked, key=lambda r: -r["mean"]))
    save(out / "legacy_grid.csv", sorted([dict(key=k, mean=r["mean"], diff_native=r["mean"] - base.mean(),
        ex=r["ex"], rest=r["rest"], unique=r["unique"]) for k, r in old.items()], key=lambda r: -r["mean"]))
    solo = []
    for op in m["external"]:
        before = old["raw|mean|" + op]["mean"]
        actual = means[names.index("solo:" + op)]
        assert abs(actual - old["raw|fine|" + op]["mean"]) < 1e-9
        solo.append(dict(external=op, native=before, fine=actual, diff=actual-before))
    save(out / "outer.csv", solo)
    controls, vectors = [], {}
    for op in cal[0]["scores"]["native"]:
        row = dict(external=op)
        for internal in ("native", "fine", "matched", "late"):
            x = np.array([c["scores"][internal][op] for c in cal])
            row[internal] = x.mean()
            vectors[op + ":" + internal] = x
        row["matched_mae"] = np.abs(vectors[op + ":matched"] - vectors[op + ":native"]).mean()
        controls.append(row)
    save(out / "scale_controls.csv", controls)
    diagnostics = {}
    for internal in ("native", "fine", "matched", "late"):
        for op in cal[0]["scores"][internal]:
            diagnostics[op + ":" + internal] = np.sum([c["diag"][internal][op] for c in cal], 0).tolist()
    checked = {x["file"]: x["results"] for x in saved["rows"]}
    assert set(checked) == set(files)
    for key, check in saved["summary"].items():
        assert abs(means[names.index(key)] - check["mean"]) < 1e-9
        assert max(abs(checked[f][key]["score"] - v) for f, v in zip(files, data[:, names.index(key)])) < 1e-9
        assert sum("direct_error" in checked[f][key] for f in files) == 12
        diagnostics[key] = check["diag"]
    health = []
    for key, raw in diagnostics.items():
        for j, rate in enumerate([1, 5]):
            a, b, c = raw[3*j:3*j + 3]
            health.append(dict(key=key, normal_budget_pct=rate, middle=a/totals[0],
                              short=b/totals[1], edge_only=c))
    save(out / "duration.csv", health)
    same = "robust:logtrim:level8"
    original = np.array([read(Path("fusion51/balance-scores/eva") / (Path(fn).stem + ".json"))
                         ["data"]["balance"]["logtrim"]["level8"] for fn in files])
    assert abs(original.mean() - old["balance|logtrim|level8"]["mean"]) < 1e-10
    series = dict(native=base, fine=data[:, names.index("solo:mean")], balanced=data[:, top[0]],
                  best_joint=data[:, top[1]], dev_choice=data[:, chosen], best_fine=data[:, best],
                  native_logtrim=original, native_ptrim=vectors["ptrim8:native"],
                  matched_ptrim=vectors["ptrim8:matched"], fine_ptrim=vectors["ptrim8:fine"])
    save(out / "series.csv", [dict(file=fn, source=src[i], cluster=int(group[i]),
         **{k: v[i] for k, v in series.items()}) for i, fn in enumerate(files)])
    save(out / "sources.csv", [dict(source=s, n=int((src == s).sum()), unique=len(set(group[src == s])),
         **{k: v[src == s].mean() for k, v in series.items()}) for s in np.unique(src)])
    delta = series["best_fine"] - series["native_ptrim"]
    mass = np.sum([r["mass"] for r in rows], 0)
    result = dict(dev=ranked[chosen], criteria=criteria, top=[ranked[i] for i in top],
                  file_count=len(files), unique=len(keep), grid=len(names), dev_sources=len(set(ds)),
                  count_above_50=int((means > .50).sum()), legacy_above_50=sum(r["mean"] > .50 for r in old.values()),
                  fine_minus_prior=float(delta.mean()), interval=cluster_interval(delta, group),
                  counts=totals.tolist(), increment_mass_share=(mass/mass.sum()).tolist(),
                  increment_positions=sum(r["n"] for r in rows), coarse_above=sum(r["higher"] for r in rows),
                  max_replay_error=max(err_dev, err_eva), same_logtrim=old["balance|logtrim|level8"]["mean"],
                  fine_logtrim=float(means[names.index(same)]))
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8", newline="\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("../tables"))
    main(parser.parse_args().out)
