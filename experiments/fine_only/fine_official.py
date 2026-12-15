"""Direct upstream metric check on the same 12 low-cost evaluation files as fine_verify."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from fine_predict import score
from fine_reader_check import rules
from fusion_eval import grade, loadpack, read, emit
from TSB_AD.evaluation.basic_metrics import basic_metricor


def check(row):
    raw, inc = (loadpack("eva", view, row) for view in ("raw","increment"))
    y, w = grade.observed(row)
    out = {}
    for k, flag in rules:
        a = score(raw, inc, row["n"], k, flag)
        out[k] = float(basic_metricor().RangeAUC_volume_opt(y.astype(int), a, w, thre=250)[-1])
    return row["file"], out


if __name__ == "__main__":
    records = read("fine15/reader_check.json")
    ref = {r["file"]: r["scores"] for r in records["rows"]}
    selected = sorted(read("tsb/mr/22000/summary.json")["series"], key=lambda r:r["n"]*(r["period"]+1))[:12]
    with ProcessPoolExecutor(4) as p:
        result = dict(p.map(check,selected))
    err = max(abs(v - ref[f][k]) for f,d in result.items() for k,v in d.items())
    assert len(result)==12 and err<1e-9
    print(len(result), err)
    emit("fine15/official_check.json",dict(rows=result,rules=records["rules"],max_error=err))
