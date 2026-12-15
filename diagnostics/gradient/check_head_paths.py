"""Check the original MR-TRACE loss, interpolation and full decoder on CPU.

No training job, benchmark labels or model checkpoint is needed. The controlled
bias interventions are not intended as estimates of experimental performance.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

from run_gradient_audit import gradients, plan, pullback


def verify_jacobian(mr):
    generator = torch.Generator().manual_seed(17)
    checks=[]
    for t in (1,7,8,9,32,33,257,2048):
        observed=torch.ones(2,t,dtype=torch.bool)
        clock=torch.arange(t,dtype=torch.float64).repeat(2,1)
        y=torch.rand((2,t),generator=generator)<.4
        for d in (8,32):
            src,ok=mr.centers(clock,observed,d)
            prm=mr.brackets(src,ok,clock)
            raw=torch.randn(src.shape,dtype=torch.float64,generator=generator,requires_grad=True)
            up,mask=mr.up(raw[:,None,:,None],ok[:,None],prm)
            assert mask.all()
            fine=torch.randn((2,t),dtype=torch.float64,generator=generator)
            z=torch.stack([fine,up[:,0,:,0],-torch.ones_like(fine)],-1)
            logits,live=mr.equivalent(z,torch.ones_like(z,dtype=torch.bool))
            assert live.all()
            loss=F.binary_cross_entropy_with_logits(logits,y.double(),reduction='sum')
            ref,refraw=torch.autograd.grad(loss,(z,raw))
            g,h,p=gradients(z.detach().numpy(),y.numpy())
            raw_g=pullback(g[...,1],plan(t,d))
            de=float(np.max(np.abs(ref.numpy()-g)))
            dr=float(np.max(np.abs(refraw.numpy()-raw_g)))
            assert de<1.e-12 and dr<1.e-12
            checks.append(dict(t=t,d=d,max_branch_error=de,max_adjoint_error=dr))
    # Irregular timestamps and geometric gaps in the real upstream kernel.
    z=torch.tensor([[[0.], [100.], [2.], [3.]]],dtype=torch.float64,requires_grad=True)
    src=torch.tensor([[0.,2.,5.,10.]],dtype=torch.float64)
    dst=torch.tensor([[0.,1.,2.,3.,5.,8.,11.]],dtype=torch.float64)
    vals,m=mr.up(z[:,None],torch.tensor([[[1,0,1,1]]],dtype=torch.bool),
                 mr.brackets(src,torch.ones_like(src,dtype=torch.bool),dst))
    assert m.tolist()==[[[True,True,False,True,True,True,True]]]
    torch.testing.assert_close(vals.flatten(),z.new_tensor([0.,0.,0.,2.,2.,2.6,3.]))
    vals.sum().backward()
    torch.testing.assert_close(z.grad.flatten(),z.new_tensor([2.,0.,2.4,1.6]))
    return checks


def norm(g):
    return None if g is None else float(torch.linalg.vector_norm(g))


def verify_model(mr,model_class,cfg,train):
    torch.manual_seed(17)
    net=model_class(cfg).cpu().eval()
    total=sum(p.numel()for p in net.parameters())
    assert total==47044495
    ids=[id(p)for g in net.decay_parameter_groups(.05)for p in g['params']]
    assert len(ids)==len(set(ids)) and set(ids)=={id(p)for p in net.parameters()if p.requires_grad}
    branches=[net,net.coarse['8'],net.coarse['32']]
    for attr in ('unpatch','point_pool','point_compress','point_score'):
        for params in zip(*(getattr(h,attr).parameters()for h in branches)):
            assert len(set(p.data_ptr() for p in params))==3
            assert all(torch.equal(params[0],p)for p in params)
    x=torch.randn(1,257,3)
    obs=torch.ones_like(x,dtype=torch.bool)
    clock=torch.arange(257,dtype=torch.float64)[None]
    ch=torch.ones(1,3,dtype=torch.bool)
    y=(torch.arange(257)[None]%19<6)
    # Check presence of each task path with matching dual-view inputs.
    mask=torch.zeros(1,3,33,dtype=torch.bool)
    mask[0,1,4]=True
    params={}
    for name,h in zip(('fine','d8','d32'),branches):
        params[name+'_unpatch']=h.unpatch.weight
        params[name+'_point_ln']=h.point_score[0].weight
        params[name+'_classifier']=h.point_score[1].weight
    for d in (8,32):
        params[f'pool_{d}']=net.atf.raw[str(d)]
    params['shared_tokenizer']=net.tokenizer.skip.weight
    params['shared_t_ff']=net.blocks[0].t_ff[0].weight
    def route(loss):
        deriv=torch.autograd.grad(loss,tuple(params.values()),allow_unused=True,retain_graph=True)
        for g in deriv:
            assert g is None or torch.isfinite(g).all()
        return {k:norm(g)for k,g in zip(params,deriv)}
    def forward(with_mask):
        native={}
        def capture(d):
            def helper(_,args,out):
                native[d]=out
            return helper
        hooks=[net.coarse[str(d)].register_forward_hook(capture(d)) for d in (8,32)]
        try:
            out=net(x,obs,clock,ch,reconstruction_mask=mask if with_mask else None,tasks='both')
        finally:
            for h in hooks:
                h.remove()
        assert out['anomaly_valid'].all() and out['root_valid'].all()
        # Follow scaled_loss's MR path and same effective denominators on one rank.
        tsad=train.masked_bce_sum(out['anomaly_logits'],y,out['anomaly_valid'])/y.numel()
        losses={'tsad':tsad}
        if with_mask:
            r=torch.tensor([[0,1,0]])
            losses['rca']=train.masked_bce_sum(out['root_logits'],r,out['root_valid'])/3
            losses['reconstruction']=out['reconstruction_sse']/8
            valid=(out['root_valid'],out['anomaly_valid'])
            loss,_=train.scaled_loss(out,{'R':r,'Y':y},valid,
                                     train.task_weights(torch.tensor([3,257,8]),1),cfg)
            torch.testing.assert_close(loss,sum(losses.values()))
        occ=[]
        for d in (8,32):
            groups=F.pad(y.float(),(0,(-257)%d)).reshape(1,-1,d).sum(-1)
            mass=F.pad(torch.ones_like(y,dtype=torch.float32),(0,(-257)%d)).reshape(1,-1,d).sum(-1)
            score=native[d][:,:mass.shape[1]]
            occ.append((mass*F.binary_cross_entropy_with_logits(score,groups/mass,reduction='none')).sum()/mass.sum())
            assert mass.sum()==257 and mass[0,-1]==1
        losses['aux_native_mean']=sum(occ)/2
        losses['tsad_plus_aux_native_mean']=tsad+losses['aux_native_mean']
        return {k:route(loss) for k,loss in losses.items()}
    normal=forward(True)
    assert all(normal['tsad'][n+'_classifier']>0 for n in ['fine','d8','d32'])
    assert all(normal['rca'][n+'_classifier'] is None for n in ['fine','d8','d32'])
    assert normal['rca']['fine_point_ln']>0 and normal['reconstruction']['fine_unpatch']>0
    for task in ['rca','reconstruction']:
        for k,v in normal[task].items():
            if k.startswith(('d8_','d32_')):assert v is None
    with torch.no_grad():
        for h in branches[1:]:
            h.point_score[1].bias.add_(-17.)
    cold=forward(False)
    with torch.no_grad():
        branches[0].point_score[1].bias.add_(-17.)
    all_low=forward(False)
    return dict(seed=17,parameters=total,optimizer_tensors=len(ids),untouched=normal,
                coarse_minus17=cold,all_minus17=all_low)


def restricted_optimum(mr):
    # 8x is the sole trainable constant on a support. The other branches
    # contribute the fixed amount giving p0 at each positive point.
    rows=[]
    for p0 in (.05,.4,.85):
        for r in (.125,.5,.875):
            y=(torch.arange(64)<round(64*r)).double()
            base=-3.*np.log1p(-p0)
            sf=base/2. if p0<.2 else base-.1
            sb=base-sf
            fine=torch.where(y.bool(),torch.full_like(y,np.log(np.expm1(sf))),torch.full_like(y,-3.))
            fixed=torch.full_like(y,np.log(np.expm1(sb)))
            def value(c):
                z=torch.stack([fine,torch.full_like(y,c),fixed],-1)
                ell,_=mr.equivalent(z,torch.ones_like(z,dtype=torch.bool))
                return float(F.binary_cross_entropy_with_logits(ell,y))
            optimum=max(0.,-3.*np.log1p(-r)-base)
            c=float(np.log(np.expm1(optimum))) if optimum>0 else None
            # Uniform grid independently checked with original model kernel.
            grid=torch.linspace(-32.,10.,4201,dtype=torch.float64)
            cases=torch.stack([fine.expand(len(grid),-1),grid[:,None].expand(-1,len(y)),fixed.expand(len(grid),-1)],-1)
            u,_=mr.equivalent(cases,torch.ones_like(cases,dtype=torch.bool))
            losses=F.binary_cross_entropy_with_logits(u,y.expand_as(u),reduction='none').mean(-1)
            q=float(grid[losses.argmin()])
            best=value(-60. if c is None else c)
            assert (abs(c-q)<=.006 if c is not None else q < -29.) and abs(best-float(losses.min()))<1.e-6
            rows.append(dict(p0=p0,positive_fraction=r,optimal_softplus=optimum,
                             finite_optimal_logit=c,grid_min_logit=q,optimum_bce=best))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-root',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    sys.path.insert(0,str(args.model_root.resolve()))
    from shifted_attention import multiresolution as mr,train
    from shifted_attention.model import SRSAACER
    from shifted_attention.config import MultiResolutionConfig
    source_files=['multiresolution.py','model.py','train.py','config.py']
    digest={name:hashlib.sha256((args.model_root/'shifted_attention'/name).read_bytes()).hexdigest()
            for name in source_files}
    assert Path(mr.__file__).resolve()==(args.model_root/'shifted_attention/multiresolution.py').resolve()
    result=dict(torch=torch.__version__,numpy=np.__version__,model_sha256=digest,
                jacobian=verify_jacobian(mr),controlled=verify_model(mr,SRSAACER,MultiResolutionConfig(),train),
                restricted=restricted_optimum(mr))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('Passed native interpolation, masked VJPs, path isolation and fixed-support controls.')


if __name__=='__main__':
    main()