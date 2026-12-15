"""Read-only verification of archived script digests and all grid receipts."""
from pathlib import Path
import csv
import json

from base import HERE, read, sha


def verify_files():
    scripts = Path(__file__).resolve().parents[1]
    with (scripts / "catalog.tsv").open(encoding="utf8", newline="") as fp:
        catalog = list(csv.DictReader(fp, delimiter="\t"))
    for row in catalog:
        path = scripts / row["current"]
        assert sha(path) == row["sha256_current"], f"Edited or missing script: {path}"
    return len(catalog)


def main():
    checked = verify_files()
    import fusion_summary as grid
    # summary() originally published two JSON files. Keep the audit read-only.
    grid.emit = lambda *_: None
    observed = grid.summary()
    expected = read(HERE / "fusion51" / "status.json")
    assert observed["done"] and all(x == 180 for x in observed["sizes"].values())
    assert observed["finished"] == observed["total"] == expected["finished"]
    assert set(observed["results"]) == set(expected["results"])
    largest_error = 0.
    for key, row in observed["results"].items():
        archived = expected["results"][key]
        assert list(row["key"]) == archived["key"]
        assert (row["win"], row["loss"]) == (archived["win"], archived["loss"])
        for field in ("mean", "gain", "ex", "rest", "unique"):
            largest_error = max(largest_error, abs(row[field] - archived[field]))
    assert largest_error < 1e-10, largest_error
    for field in ("winner", "selection", "chosen_eval"):
        assert list(observed[field]["key"]) == expected[field]["key"], field
    assert len(observed["by_file"]) == 180
    for left, right in zip(observed["by_file"], expected["by_file"]):
        assert list(left[:2]) == right[:2]
        assert max(abs(x-y) for x,y in zip(left[2:], right[2:])) < 1e-10
    print(json.dumps({
        "catalog_files": checked,
        "completed_grid_cells": observed["finished"],
        "distinct_rules": len(observed["results"]),
        "max_abs_metric_error": largest_error,
        "dev_selection": observed["selection"]["key"],
        "dev_selected_eva": observed["chosen_eval"]["mean"],
        "retrospective_eva_top": observed["winner"]["key"],
        "retrospective_eva_mean": observed["winner"]["mean"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
