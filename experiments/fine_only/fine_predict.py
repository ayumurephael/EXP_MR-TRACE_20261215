"""Frozen MR-TRACE readout. The model runs all encoders and ATF, but no coarse decoders."""
from pathlib import Path

import numpy as np

from fusion_ops import DIMS, aligned, clock, merge, pool, sp, isp, windows
from fusion_pair import combine
from fusion_balance import estimators, blends


def readout(bundle, n, view, scaled=False):
    """Read exactly one column from each window, even for historical four-column dumps."""
    sequence = []
    for d in DIMS:
        centers = clock(n, d, view)
        z = bundle["w" + str(d)][..., 0].astype(np.float64)
        if scaled:
            # For fully observed benchmark rows, all three original supports are valid.
            z = isp(sp(z) / 3.)
        sequence.append(np.interp(np.arange(n), centers, merge(z, len(centers))))
    return np.stack(sequence)


def score(raw, increment, n, key="joint:mean/logit:l4", scaled=False):
    """One fixed fusion key, without labels or file identifiers."""
    kind, first, *last = key.split(":")
    a = readout(raw, n, "raw", scaled)
    if kind == "solo" and not last:
        return pool(a, [first])[first]
    h = readout(increment, n, "increment", scaled)
    if kind == "joint" and len(last) == 1:
        level, delta = first.split("/")
        return combine(pool(a, [level])[level], pool(h, [delta])[delta])[last[0]]
    if kind == "robust" and len(last) == 1:
        return blends(estimators(a)[first], pool(h, ["mean"])["mean"])[last[0]]
    raise ValueError(key)


def fine_forward(net, values, observed, time, channels):
    """Follow the pinned model forward through the fine decoder only."""
    from shifted_attention import multiresolution as mr
    x, seen, clock_in, rows = mr.prepare(values, observed, time, channels, None)
    features, masks, clocks, valid, obs = {}, {}, {}, {}, {}
    for d in mr.SCALES:
        tok, mask, obs[d], _, _, _ = mr.tokenize_at(net, x, seen, clock_in, rows, d)
        masks[d] = mask
        clocks[d], valid[d] = mr.centers(clock_in, rows, d * net.config.patch_width)
        features[d] = net.encode(tok, mask, mask)
    remat = mr.activation_policy(net.config, *masks[1].shape, net.activation_extra_gib).decoder
    enhanced = net.atf(features, masks, clocks, valid, net._run, remat, False)
    fine, _ = net.point_evidence(enhanced[1], obs[1], remat, need_tsad=True, need_rca=False)
    return fine[:, :values.shape[1]].float()


def packets(net, x, include_increment=True):
    """Simple CUDA inference for finite, fully observed [T,C] inputs. No evaluation imports."""
    import torch
    from shifted_attention.evaluation.softplus import block_view, normalize_window
    from neural50 import _grid
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("expected nonempty finite [T,C]")
    if net.training:
        raise ValueError("use eval mode")
    raw, increment = {}, {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for d in DIMS:
            for path in range(1 + int(include_increment)):
                u, _ = _grid(x, d, "increment") if path else block_view(x, d)
                out = []
                for i in windows(len(u)):
                    v = torch.as_tensor(normalize_window(u[i:i+2048])[0], device="cuda")[None]
                    t = torch.arange(v.shape[1], device="cuda", dtype=torch.float64)[None]
                    c = torch.ones((1, v.shape[2]), device="cuda", dtype=torch.bool)
                    z = fine_forward(net, v, torch.ones_like(v, dtype=torch.bool), t, c)
                    out.append(z[0].cpu().numpy())
                (increment if path else raw)["w" + str(d)] = np.stack(out)[..., None]
    return raw, increment


def infer(net, x, key="joint:mean/logit:l4", scaled=False):
    raw, inc = packets(net, x, not key.startswith("solo:"))
    return score(raw, inc, len(x), key, scaled)


if __name__ == "__main__":
    import argparse
    import torch
    from shifted_attention.evaluation.inference import Predictor
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("observations", type=Path, help="numeric [T,C] .npy, no label")
    parser.add_argument("output", type=Path)
    parser.add_argument("--key", default="joint:mean/logit:l4")
    parser.add_argument("--scaled", action="store_true")
    args = parser.parse_args()
    model = Predictor(args.checkpoint, "cuda").model.eval()
    x = np.load(args.observations, allow_pickle=False)
    np.save(args.output, infer(model, x, args.key, args.scaled), allow_pickle=False)
