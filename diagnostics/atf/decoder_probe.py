"""Decompose the FP32 MR detector score, then swap terminal maps on identical representations.

Requires atf_probe.py from this experiment. No optimizer step or benchmark labels.
Exports only aggregate diagnostics. All native logits are checked before publishing.
"""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
import atf_probe as ap

S = ap.S

def summary(v):
    return dict(mean=v.mean().item(), std=v.std(unbiased=False).item(),
                minimum=v.min().item(), maximum=v.max().item())

def suffix(net, d):
    h = net if d == 1 else net.coarse[str(d)]
    return h.point_score[0], h.point_score[1]

def parameters(net, d):
    ln, linear = suffix(net,d)
    return (ln.weight.double(),ln.bias.double(),ln.eps,linear.weight.double().flatten(),
            linear.bias.double().squeeze())

def measure_params(net):
    out = {}
    for d in S:
        g,b,eps,w,c = parameters(net,d)
        out[str(d)] = dict(dimension=w.numel(), linear_bias=c.item(),
                           ln_bias_contribution=(w@b).item(), ln_offset_l2=b.norm().item(),
                           weight_l2=w.norm().item(), effective_weight_l2=(w*g).norm().item(),
                           gamma=summary(g),eps=eps)
    for d in S:
        g,b,eps,w,c=parameters(net,d)
        out[str(d)]['weight_cosine'] = {
            str(j):F.cosine_similarity(w,parameters(net,j)[3],dim=0).item() for j in S}
    return out

def replay_decoder(net, h, source, decoder, original):
    # Capture the point summary before the terminal LayerNorm.
    pre,post = [],[]
    ln,linear = suffix(net,decoder)
    def capture(m,args,output):
        pre.append(args[0].reshape(-1,linear.in_features))
        post.append(output.reshape(-1,linear.in_features))
    hook = ln.register_forward_hook(capture)
    try:
        z = ap.readout(net, h, source, decoder).flatten().double()
    finally:
        hook.remove()
    if source == decoder:
        torch.testing.assert_close(z,original.reshape(-1).double(),rtol=0,atol=1e-5)
    a = torch.cat(pre).double()
    u = torch.cat(post).double()
    assert z.numel()==a.shape[0]==ap.T//source and a.shape==u.shape
    gamma,beta,eps,w,bias = parameters(net,decoder)
    n = F.layer_norm(a, (w.numel(),), None,None,eps)
    eff = w*gamma
    lin_constant = bias+w@beta
    projection = n@eff
    estimated = lin_constant+projection
    # Also recompute from captured FP32 post-LN activation independently.
    errors = dict(formula=(z-estimated).abs().max().item(),
                  post_linear=(z-(u@w+bias)).abs().max().item(),
                  layernorm=(u-(n*gamma+beta)).abs().max().item())
    assert max(errors.values())<1e-4,errors
    out = dict(points=z.numel(), score=summary(z), dot=summary(projection),
               ungained_dot=summary(n@w), gamma_effect=summary(projection-n@w),
               pre_l2=summary(a.norm(dim=-1)), unit_l2=summary(n.norm(dim=-1)),
               classifier_input_l2=summary(u.norm(dim=-1)),
               post_cosine=summary(F.cosine_similarity(u,w[None,:],dim=-1)),
               effective_cosine=summary(F.cosine_similarity(n,eff[None,:],dim=-1)),
               pre_time_std_rms=a.var(dim=0,unbiased=False).mean().sqrt().item(),
               normalized_time_std_rms=n.var(dim=0,unbiased=False).mean().sqrt().item(),
               centroid_l2=n.mean(0).norm().item(),
               normalized_energy_ratio=(n.mean(0).square().sum()/n.square().sum(1).mean()).item(),
               errors=errors,linear_only={},ln_linear={})
    for j in S:
        g,b,e,v,c = parameters(net,j)
        y = u@v+c
        x = F.layer_norm(a,(v.numel(),),g,b,e)@v+c
        if j==decoder:
            torch.testing.assert_close(y,z,rtol=0,atol=1e-4)
            torch.testing.assert_close(x,z,rtol=0,atol=1e-4)
        out['linear_only'][str(j)] = summary(y)
        out['ln_linear'][str(j)] = summary(x)
    return out

@torch.no_grad()
def run(net,data,device):
    net.eval().requires_grad_(False)
    assert net.atf.mode == 'split'
    rows = {}
    for tag,x,_ in data:
        with ap.record_heads(net,True) as saved:
            net(*ap.args_for(x,device),tasks='tsad')
        all_scores = {1:saved['aligned'][...,0], **saved['native']}
        rows[tag] = {f'{s}_into_{d}':replay_decoder(net,saved['features'][s],s,d,all_scores[s])
                     for s in S for d in S}
        print(tag,'native mean logits', [rows[tag][f'{s}_into_{s}']['score']['mean'] for s in S], flush=True)
    return dict(heads=measure_params(net),rows=rows)

def main():
    ap_args=argparse.ArgumentParser()
    ap_args.add_argument('--checkpoint',type=Path)
    ap_args.add_argument('--manifest',default='dev.json')
    ap_args.add_argument('--data-dir',type=Path)
    ap_args.add_argument('--out',type=Path,default=Path('decoder-probe.json'))
    ap_args.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args=ap_args.parse_args()
    if args.checkpoint is None:
        from base import ck
        args.checkpoint=ck('mr',22000)
    assert ap.sha(args.checkpoint)==ap.EXPECTED
    torch.manual_seed(17)
    torch.set_float32_matmul_precision('highest')
    if args.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(min(1.,6*2**30/torch.cuda.get_device_properties(0).total_memory))
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    data=list(ap.windows(args.manifest,args.data_dir))
    assert len(data)==12
    predictor=ap.Predictor(args.checkpoint,args.device)
    assert predictor.is_mr and not predictor.tsad_only
    out=run(predictor.model,data,args.device)
    out.update(checkpoint_sha256=ap.EXPECTED,source_sha256=ap.sha(__file__),
               atf_sha256=ap.sha(ap.__file__),architecture_sha256=ap.sha(ap.mr.__file__),
               torch=torch.__version__,device=args.device,mode='FP32 forward, FP64 decomposition')
    if args.device=='cuda':
        out.update(gpu=torch.cuda.get_device_name(),
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved())
    args.out.write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
    print('saved',args.out,flush=True)

if __name__=='__main__':
    main()