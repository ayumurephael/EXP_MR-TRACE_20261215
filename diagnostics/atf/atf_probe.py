"""Probe ATF feature dependencies and output heads using a trusted MR-TRACE snapshot.

Run in a dedicated process. No optimizer steps. Only aggregate statistics are exported.
The original benchmark environment supplies base.ck and base.observations as defaults.
Alternatively specify --checkpoint, --data-dir, --manifest and --out.
"""
import argparse
import hashlib
import json
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import torch
from torch.nn import functional as F
from scipy.stats import rankdata

from shifted_attention import multiresolution as mr
from shifted_attention.evaluation.inference import Predictor
from shifted_attention.evaluation.softplus import normalize_window

EXPECTED = '77f8366636d4fe1bbdd8793d6da8eaa452024fd3c6c031836cba9b5223c77e4a'
S = (1, 8, 32)
T = 2048

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for data in iter(lambda: f.read(2**20), b''):
            h.update(data)
    return h.hexdigest()

def windows(manifest, data_dir):
    for row in json.loads(Path(manifest).read_text('utf8')):
        if not row['file'].startswith(('023_', '040_', '120_')):
            continue
        if data_dir is None:
            from base import observations
            v = observations(row)
        else:
            import pandas as pd
            p = Path(data_dir) / row['file']
            assert sha(p) == row['source_sha']
            v = pd.read_csv(p, usecols=lambda c: c != 'Label').dropna().to_numpy(dtype=np.float32)
        assert v.shape == (row['n'], row['channels']) and np.isfinite(v).all()
        for pos, j in zip(('first', 'middle', 'last'), (0, (len(v)-T)//2, len(v)-T)):
            yield row['file'][:3]+'_'+pos, normalize_window(v[j:j+T])[0], None
    rng = np.random.default_rng(17)
    x = rng.normal(size=(3,T,4)).astype('float32')
    y = np.zeros((3,T), dtype='float32')
    x[1,512:1536,:2] += 4
    y[1,512:1536] = 1
    x[2,1024,0] += 12
    y[2,1024] = 1
    for i, tag in enumerate(('normal', 'persistent', 'pulse')):
        yield tag, normalize_window(x[i])[0], y[i]

def args_for(x, device):
    v = torch.as_tensor(x, device=device)[None]
    return (v, torch.ones_like(v, dtype=torch.bool),
            torch.arange(len(x), device=device, dtype=torch.float64)[None],
            torch.ones((1,x.shape[1]), device=device, dtype=torch.bool))

@contextmanager
def record_heads(net, capture_fusion=False):
    saved = {}
    hooks = []
    if capture_fusion:
        def save_atf(_m, args, out):
            saved['args'] = args
            saved['features'] = out
        hooks.append(net.atf.register_forward_hook(save_atf))
    def capture_native(module, args, out):
        saved['native'][module.scale_probe] = out
    saved['native'] = {}
    for d in (8,32):
        module = net.coarse[str(d)]
        module.scale_probe = d
        hooks.append(module.register_forward_hook(capture_native))
    orig = mr.equivalent
    def tap(z, valid):
        assert valid.all()
        saved['aligned'] = z
        return orig(z, valid)
    mr.equivalent = tap
    try:
        yield saved
    finally:
        mr.equivalent = orig
        for h in hooks:
            h.remove()
        for d in (8,32):
            del net.coarse[str(d)].scale_probe

def describe(z, y):
    x = z.detach().double().cpu().numpy().reshape(-1)
    attrs = dict(mean=float(x.mean()), std=float(x.std()), low=float(x.min()), high=float(x.max()))
    if y is not None:
        mask = y.astype(bool)
        attrs['negative'] = float(x[~mask].mean())
        if mask.any():
            attrs['positive'] = float(x[mask].mean())
    return attrs

def compare(z, ref):
    a = z.detach().double().cpu().numpy().reshape(-1)
    b = ref.detach().double().cpu().numpy().reshape(-1)
    dx = np.abs(a-b)
    da = np.abs(rankdata(a)-rankdata(b)) / len(a)
    return dict(mae=float(dx.mean()), maximum=float(dx.max()), rank_mae=float(da.mean()),
                changed=int((dx>1e-6).sum()))

def readout(net, feature, src, head):
    n = T//src
    obs = torch.ones((1,feature.shape[1],n), device=feature.device, dtype=torch.bool)
    assert n == feature.shape[2]*net.config.patch_width
    if head == 1:
        return net.point_evidence(feature,obs,False,need_rca=False)[0]
    return net.coarse[str(head)](feature,obs,False)

def reroute(net, cache, exclude, erase=True, stream=None):
    gates = {}
    hooks = []
    # Direct inputs to target 1 only. Stage 1 has {1,8}; stage 2 has {1,8,32}.
    # Other destinations keep their original computations.
    def mask_gate(name, which):
        def apply(gate, args, out):
            vals, ok, g = out
            ix = [j for j,d in enumerate(gate.scales)
                  if d in exclude and (stream is None or which==stream)]
            if ix:
                ok = ok.clone()
                ok[...,ix] = False
                # Remove the missing input from gate conditioning as well.
                if erase:
                    g = gate.gate(torch.cat([torch.zeros_like(t) if j in ix else t
                                             for j,t in enumerate(vals)], -1))
            w = mr.safe_weights(g.float(), ok, -1)
            assert (w.sum(-1)-1).abs().max().item() < 1e-5
            gates[name] = w.mean((0,1,2)).tolist()
            return vals,ok,g
        return apply
    for i, layer in enumerate(net.atf.layers):
        for j, g in enumerate(layer['1']):
            name = 'stage'+str(i+1)+'_'+('temporal','relational')[j]
            hooks.append(g.register_forward_hook(mask_gate(name,j)))
    try:
        fused = net.atf(*cache['args'])
        return readout(net,fused[1],1,1), gates
    finally:
        for h in hooks:
            h.remove()

@torch.no_grad()
def intervene(net,x,y,device):
    net.eval()
    with record_heads(net,True) as saved:
        out = net(*args_for(x,device), tasks='tsad')
    fine = saved['aligned'][...,0]
    assert out['anomaly_valid'].all()
    baseline,gates = reroute(net,saved,())
    torch.testing.assert_close(fine, baseline, rtol=0, atol=1e-5)
    bypass = readout(net,saved['args'][0][1],1,1)
    variants = {}
    for name,drop,erase,stream in (
        ('cut_8',(8,),True,None), ('cut_32',(32,),True,None),
        ('cut_all',(8,32),True,None), ('cut_temporal',(8,32),True,0),
        ('cut_relational',(8,32),True,1), ('cut_8_keep_gate',(8,),False,None),
        ('cut_32_keep_gate',(32,),False,None)):
        z,_ = reroute(net,saved,drop,erase,stream)
        variants[name] = dict(**compare(z,fine),output=describe(z,y))
        if name=='cut_all':
            torch.testing.assert_close(z,bypass,rtol=0,atol=1e-5)
    swaps = {}
    for src in S:
        for head in S:
            z = readout(net,saved['features'][src],src,head)
            swaps[f'{src}_into_{head}'] = describe(z,y if src==1 else None)
            if src==head:
                original = fine if head==1 else saved['native'][head]
                torch.testing.assert_close(z,original,rtol=0,atol=1e-5)
    return dict(gates=gates, controls=variants, swaps=swaps,
                native=describe(fine,y), baseline_max_error=compare(baseline,fine)['maximum'])

def gradient_probe(net,x,y,device):
    # Freeze the encoder. Differentiate final classifiers and both stages of ATF.
    net.train().requires_grad_(False)
    paths = {}
    for d,decoder in ((1,net),(8,net.coarse['8']),(32,net.coarse['32'])):
        linear = decoder.point_score[1]
        paths[f'head_{d}_weight'] = linear.weight
        paths[f'head_{d}_bias'] = linear.bias
    for i,layer in enumerate(net.atf.layers):
        for j,g in enumerate(layer['1']):
            for name,proj in g.proj.items():
                paths[f'stage{i+1}_stream{j}_{name}_to_1'] = proj.weight
    for param in paths.values():
        param.requires_grad_(True)
    with record_heads(net) as cache:
        out = net(*args_for(x,device),tasks='tsad')
    labels = torch.tensor(y,device=device)[None]
    loss = F.binary_cross_entropy_with_logits(out['anomaly_logits'].float(),labels)
    aux = []
    for d in (8,32):
        valid = labels.reshape(1,-1,d).mean(-1)
        score = cache['native'][d].float()
        assert score.shape==valid.shape
        aux.append(F.binary_cross_entropy_with_logits(score,valid))
    stacked = torch.stack(aux).mean()
    result = dict(joint_loss=loss.item(),aux_mean=stacked.item(),aux_losses=[a.item() for a in aux])
    for key,obj in [('joint',loss),('plus_aux',loss+stacked)]:
        grads = torch.autograd.grad(obj, list(paths.values()), retain_graph=(key=='joint'))
        assert all(g.isfinite().all() for g in grads)
        result[key] = {name:(g.item() if name.endswith('_bias') else g.double().norm().item())
                       for name,g in zip(paths,grads)}
    net.eval().requires_grad_(False)
    return result

def run(net, data, device):
    assert net.atf.mode == 'split' and tuple(mr.SCALES)==S
    rows = {}
    for tag,x,y in data:
        rec = intervene(net,x,y,device)
        if y is not None:
            rec['gradient'] = gradient_probe(net,x,y,device)
        rows[tag] = rec
        print(tag,'all-cut MAE',rec['controls']['cut_all']['mae'],flush=True)
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint',type=Path)
    ap.add_argument('--manifest',default='dev.json')
    ap.add_argument('--data-dir',type=Path)
    ap.add_argument('--out',type=Path,default=Path('atf-probe.json'))
    ap.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args = ap.parse_args()
    if args.checkpoint is None:
        from base import ck
        args.checkpoint = ck('mr',22000)
    assert sha(args.checkpoint)==EXPECTED, 'Use the exact trusted MR-TRACE training checkpoint'
    torch.manual_seed(17)
    torch.set_float32_matmul_precision('highest')
    if args.device=='cuda':
        torch.cuda.set_per_process_memory_fraction(min(1.,6*2**30/torch.cuda.get_device_properties(0).total_memory))
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    data = list(windows(args.manifest,args.data_dir))
    assert len(data)==12
    predictor = Predictor(args.checkpoint,args.device)
    assert predictor.is_mr and not predictor.tsad_only
    rows = run(predictor.model,data,args.device)
    out = dict(source_sha256=sha(__file__),checkpoint_sha256=EXPECTED,
               architecture_sha256=sha(mr.__file__),torch=torch.__version__,
               mode='fp32',device=args.device,rows=rows)
    if args.device=='cuda':
        out['gpu'] = torch.cuda.get_device_name()
        out['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        out['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
    args.out.write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
    print('saved',args.out,flush=True)

if __name__=='__main__':
    main()