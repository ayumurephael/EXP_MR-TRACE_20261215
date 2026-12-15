"""Build just the frozen MR 22k baseline inputs for the view and fusion stages.

Use a new workspace. Run export, infer, grade in separate processes in order.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from base import ARCH, HERE, ck, emit, read, sha, taskdir

MODEL = "mr"
STEP = 22000
DIGEST = "77f8366636d4fe1bbdd8793d6da8eaa452024fd3c6c031836cba9b5223c77e4a"
WEIGHTS = HERE / "weights" / "mr22000.pt"


def verify():
    meta = read(WEIGHTS.with_suffix(".json"))
    assert meta["model"] == MODEL and meta["step"] == STEP
    assert meta["checkpoint"] == DIGEST and meta["weights"] == sha(WEIGHTS)


def export():
    # ck is the full checkpoint resolver from base, captured before a100
    # redirects subsequent model reads to the small TSAD export.
    from shifted_attention.evaluation.inference import export_checkpoint
    import torch
    src = ck(MODEL, STEP)
    if WEIGHTS.exists() and WEIGHTS.with_suffix(".json").exists():
        verify()
        print("Reusing verified detector export")
        return
    assert sha(src) == DIGEST, "Need the exact trusted MR 22k training checkpoint"
    state = torch.load(str(src), map_location="meta", weights_only=False, mmap=True)
    assert state["model_config"]["architecture_id"] == ARCH[MODEL]
    assert state["step"] == STEP and state["cursor"] == STEP * 24
    export_checkpoint(src, WEIGHTS, "tsad")
    data = torch.load(str(WEIGHTS), map_location="cpu", weights_only=True)
    assert data["checkpoint_sha256"] == DIGEST
    emit(WEIGHTS.with_suffix(".json"), dict(model=MODEL, step=STEP, checkpoint=DIGEST, weights=sha(WEIGHTS)))
    verify()


def infer():
    import a100
    import torch
    verify()
    a100.checks()
    worker = a100.portable()
    torch.cuda.set_per_process_memory_fraction(.22)
    for split in ("dev", "eva"):
        if not worker.process(MODEL, STEP, split):
            raise RuntimeError(f"Incomplete {split} cache. Inspect errors and rerun infer.")


def score(workers):
    import a100
    import grade
    verify()
    a100.checks()
    rows = read("eva.json")
    assert len(rows) == 180 and (taskdir(MODEL, STEP) / "inferred.json").is_file()
    grade.install(False)
    grade.mark(False)
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(grade.one, (MODEL, STEP, r)) for r in rows]
        for future in as_completed(jobs):
            future.result()
    grade.publish(MODEL, STEP, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["export", "infer", "grade"])
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()
    if args.stage == "export":
        export()
    elif args.stage == "infer":
        infer()
    else:
        score(args.workers)
