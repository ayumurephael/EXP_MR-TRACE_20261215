"""Build the standalone readout diagnosis page from a verified snapshot and tables."""
import argparse
import csv
import json
from pathlib import Path

from fine_tables import read


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tables", type=Path, default=Path("../tables"))
    cli.add_argument("--output", type=Path, default=Path("../../reports/diagnosis.html"))
    args = cli.parse_args()
    directory = args.tables
    d = read(directory/"summary.json")
    assert d["grid"] == 3632 and d["dev"]["key"] == "joint:mean/logit:l4"
    assert abs(d["fine_logtrim"] - 0.5009522396982418) < 1e-10
    check = read("fine15/reader_check.json")
    assert len(check["probes"]) == 36 and max(x["error"] for x in check["probes"]) == 0
    payload = {}
    for name in ("duration_sources","sources","series","outer","scale_controls","fine_grid"):
        with (directory/(name+".csv")).open(encoding="utf-8",newline="") as f:
            payload[name] = list(csv.DictReader(f))
    assert len(payload["series"]) == 180 and len(payload["fine_grid"]) == d["grid"]
    assert abs(float(payload["scale_controls"][5]["matched"]) - 0.5018837991189569) < 1e-10
    assert read("fusion51/status.json")["finished"] == 6312
    payload["probes"] = {s: row["share"] for s,row in read("fusion51/orig_probe.json").items()}
    data = json.dumps(payload, ensure_ascii=False, separators=(",",":")).replace("<", "\\u003c")
    template = Path(__file__).parent/"templates/diagnosis.html"
    html = template.read_text(encoding="utf-8").replace("/*RECEIPTS*/null", data)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(html, encoding="utf8", newline="\n")
    print(args.output, len(html.encode()), "bytes")


if __name__ == "__main__":
    main()
