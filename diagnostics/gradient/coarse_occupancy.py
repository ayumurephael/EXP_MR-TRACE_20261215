"""Prototype of an independent auxiliary loss. Frozen benchmark scoring never calls it.

Inputs are pre-interpolation coarse-decoder logits. Use only on batches which
already contribute to the point BCE. Pass the exact global point weight from
the parent training loop after reducing valid counts across all ranks.
"""
import torch
import torch.nn.functional as F


def coarse_sum(native_logits, y, point_valid, stride):
    """Point-count weighted soft-label BCE sum on non-overlapping coarse bins."""
    if y.ndim!=2 or y.shape!=point_valid.shape or point_valid.dtype!=torch.bool:
        raise ValueError('expected y and boolean point_valid with shape [B,T]')
    if stride not in (8,32):
        raise ValueError('stride must be 8 or 32')
    n=(y.shape[1]+stride-1)//stride
    if native_logits.ndim!=2 or native_logits.size(0)!=y.size(0) or native_logits.size(1)<n:
        raise ValueError('pre-interpolation native grid is too short')
    # Drop patch-padding tokens, keep the partial last interval.
    dtype=torch.float64 if native_logits.dtype==torch.float64 else torch.float32
    z=native_logits[:,:n].to(dtype)
    target=torch.where(point_valid,y,0.).to(dtype)
    def reduce(values):
        return F.pad(values,(0,n*stride-y.size(1))).unflatten(-1,(n,stride)).sum(-1)
    count=reduce(point_valid).to(dtype)
    occupancy=reduce(target)/count.clamp_min(1)
    z=torch.where(count>0,z,0.)
    return (count*F.binary_cross_entropy_with_logits(z,occupancy,reduction='none')).sum()


def auxiliary_sum(logits8,logits32,y,point_valid):
    """An unnormalized two-head auxiliary numerator, with the same denominator as TSAD."""
    return .5*(coarse_sum(logits8,y,point_valid,8)+coarse_sum(logits32,y,point_valid,32))


def selftest():
    torch.manual_seed(17)
    checks=0
    for t in [1,7,8,9,31,32,33,257]:
        y=(torch.rand(3,t)>.6).double()
        valid=torch.rand(3,t)>.25
        valid[-1]=False
        y=y.masked_fill(~valid,float('nan'))
        for d in [8,32]:
            z=torch.randn(3,(t+d-1)//d+3,dtype=torch.float64)
            z[-1]=float('nan')
            z.requires_grad_(True)
            loss=coarse_sum(z,y,valid,d)
            # Independent reference: one copy of the logit per valid point.
            rep=z.repeat_interleave(d,dim=1)[:,:t]
            ref=F.binary_cross_entropy_with_logits(rep[valid],y[valid],reduction='sum')
            torch.testing.assert_close(loss,ref,atol=1.e-12,rtol=1.e-12)
            direct=torch.autograd.grad(loss,z)[0]
            torch.testing.assert_close(direct,torch.autograd.grad(ref,z)[0],atol=1.e-12,rtol=1.e-12)
            assert torch.isfinite(direct).all() and not direct[-1].any()
            checks+=1
    # Simulate two ranks with different positive and valid point counts.
    a=torch.randn(2,5,dtype=torch.float64,requires_grad=True)
    b=torch.randn(2,2,dtype=torch.float64,requires_grad=True)
    y=(torch.rand(2,33)>.5).double()
    valid=torch.ones_like(y,dtype=torch.bool)
    valid[1,5:]=False
    solo=auxiliary_sum(a,b,y,valid)/valid.sum()
    criterion=sum(auxiliary_sum(a[i:i+1],b[i:i+1],y[i:i+1],valid[i:i+1])*
                  (2/float(valid.sum())) for i in range(2))/2
    torch.testing.assert_close(solo,criterion)
    for p,q in zip(torch.autograd.grad(solo,(a,b)),torch.autograd.grad(criterion,(a,b))):
        torch.testing.assert_close(p,q)
    print(checks,'masked tail checks and one simulated two-rank gradient check passed')


if __name__=='__main__':
    selftest()