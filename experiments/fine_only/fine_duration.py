"""Source-level duration diagnostics from the matched 180-file readout replays."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from fine_tables import read, save


def summarize(out):
    verified = {r["file"]: r["results"] for r in read("fine15/verified.json")["rows"]}
    reader = {r["file"]: r["scores"] for r in read("fine15/reader_check.json")["rows"]}
    direct = read("fine15/official_check.json")
    assert len(direct["rows"]) == 12 and set(reader) == set(verified) and len(reader) == 180
    assert max(abs(reader[f][k] - s) for f, d in direct["rows"].items() for k, s in d.items()) < 1e-9
    records = [read(p) for p in sorted(Path("fine15/replay-eva").glob("*.json"))]
    assert set(reader) == {r["file"] for r in records}
    groups = defaultdict(list)
    for r in records:
        for g in ["All", r["source"]]:
            groups[g].append(r)
        if r["source"] != "Exathlon":
            groups["Outside Exathlon"].append(r)
    results = []
    for group in sorted(groups):
        rows = groups[group]
        m, short, long = np.sum([r["counts"] for r in rows], axis=0)
        for k in ("mean:native", "mean:fine", "ptrim8:native", "ptrim8:matched",
                  "solo:balanced", "joint:trim/adj:l4", "robust:logtrim:level8"):
            def get(r):
                scores = verified[r["file"]]
                if k in scores:
                    return scores[k]["diag"]
                op, head = k.split(":")
                return r["diag"][head][op]
            stats = np.sum([get(r) for r in rows], axis=0)
            for i, p in enumerate((1,5)):
                a,b,c = stats[3*i:3*i+3]
                results.append(dict(source=group, n=len(rows), key=k, budget=p, long_events=long,
                    middle_points=m, middle_hits=a, middle=a/m if m else "",
                    short_points=short, short_hits=b, short=b/short if short else "",
                    edge_only=c if long else ""))
    out.mkdir(exist_ok=True, parents=True)
    save(out / "duration_sources.csv", results)
    print(len(results), "duration summaries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("../tables"))
    summarize(parser.parse_args().out)
