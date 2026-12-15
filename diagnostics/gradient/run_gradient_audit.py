"""Counterfactual output-space gradients for a frozen MR-TRACE checkpoint.

Only the external 1x windows have exactly the rowwise target of the native
task. No optimization, label-dependent score transformation, or prediction.
All gradient magnitudes are before division by the number of valid targets.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

SCALES = (1, 8, 32)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def starts(n):
    end = max(0, n-2048)
    x = list(range(0, end + 1, 512))
    if x[-1] != end:
        x.append(end)
    return np.array(x)


def plan(n, d):
    """Regular physical clock, including the actual length of a partial tail."""
    first = np.arange(0, n, d)
    src = (first + np.minimum(first+d,n)-1)/2
    dst = np.arange(n)
    hi = np.searchsorted(src, dst).clip(0, len(src)-1)
    lo = np.where(src[hi] <= dst, hi, np.maximum(hi-1, 0))
    f = np.where(lo==hi, 0., (dst-src[lo])/np.where(lo==hi,1.,src[hi]-src[lo]))
    return lo, hi, np.clip(f,0.,1.), len(src)


def pullback(g, geometry):
    """A.T @ g per window. No interpolation across window edges."""
    lo,hi,f,m = geometry
    offsets = np.arange(len(g))[:,None]*m
    a = np.bincount((lo+offsets).ravel(), (g*(1-f)).ravel(), minlength=len(g)*m)
    b = np.bincount((hi+offsets).ravel(), (g*f).ravel(), minlength=len(g)*m)
    return (a+b).reshape(len(g),m)


def gradients(z, y):
    """Return joint, separate (sum of three BCEs), and implied Bernoulli P."""
    s = np.logaddexp(0.,z).mean(-1)
    p = -np.expm1(-s)
    sigma = np.exp(-np.logaddexp(0.,-z))
    # For y=1 compute 1-1/p as -exp(-s)/p without catastrophic cancellation.
    g = np.where(y, -np.exp(-s)/p, 1.)[...,None]*sigma/3
    h = np.where(y[...,None], -np.exp(-np.logaddexp(0.,z)), sigma)
    return g,h,p


def audit(z, y, out):
    assert z.shape == y.shape+(3,)
    g,h,_ = gradients(z,y)
    assert np.isfinite(g).all() and np.isfinite(h).all()
    out['positions'] += int(y.size)
    out['positive_positions'] += int(y.sum())
    for j,d in enumerate(SCALES):
        geom = plan(y.shape[1],d)
        pos = pullback(y.astype(float),geom)
        neg = pullback((~y).astype(float),geom)
        mixed = (pos>0)&(neg>0)
        pure_pos = (pos>0)&(neg==0)
        key = str(d)+'/'
        out[key+'knots'] += int(pos.size)
        out[key+'mixed'] += int(mixed.sum())
        out[key+'pure_positive'] += int(pure_pos.sum())
        for method,signal in [('joint',g[...,j]),('independent',h[...,j])]:
            k = key+method+'/'
            back = pullback(signal,geom)
            if not np.isclose(back.sum(),signal.sum(),atol=1e-9,rtol=1e-10):
                raise ArithmeticError('pullback not mass preserving')
            out[k+'positive_l1'] += float(-signal[y].sum())
            out[k+'negative_l1'] += float(signal[~y].sum())
            out[k+'knots_l1'] += float(np.abs(back).sum())
            out[k+'mixed_down'] += int((mixed & (back>0)).sum())
            out[k+'mixed_up'] += int((mixed & (back<0)).sum())
            out[k+'positive_up'] += int((pure_pos & (back<0)).sum())
            out[k+'mixed_l1'] += float(np.abs(back[mixed]).sum())


def evaluate(job):
    root,data,cache,ck,row=job
    name=row['file']
    f=data/name
    if sha(f)!=row['source_sha']:
        raise ValueError('input checksum mismatch: '+name)
    df=pd.read_csv(f)
    y=df.loc[df.drop(columns='Label').notna().all(axis=1),'Label'].to_numpy()
    if len(y)!=row['n'] or not np.isin(y,[0,1]).all():
        raise ValueError('invalid labels or length: '+name)
    y=y.astype(bool)
    with np.load(cache/(Path(name).stem+'.npz'),allow_pickle=False) as a:
        if str(a['filename'])!=name or str(a['checkpoint'])!=ck or str(a['source'])!=row['source_sha'] or str(a['view'])!='raw' or float(a['error'])>1e-6:
            raise ValueError('cache mismatch: '+name)
        w=a['w1']
    pos=starts(len(y)); width=min(len(y),2048)
    if w.shape!=(len(pos),width,4) or not np.isfinite(w).all():
        raise ValueError('invalid cached window: '+name)
    out=Counter()
    error=0.
    for j in range(0,len(pos),64):
        block=w[j:j+64].astype(np.float64)
        labels=y[pos[j:j+64,None]+np.arange(width)]
        z=block[...,:3]
        s=np.logaddexp(0.,z).mean(-1)
        error=max(error,float(np.abs(s-np.logaddexp(0.,block[...,3])).max()))
        audit(z,labels,out)
    if error>1e-4:
        raise ArithmeticError('equivalent score error: '+str(error))
    return dict(id=name.split('_')[0],file=name,sums=dict(out),replay_max_abs=error)


def ratio(a,b):
    return a/b if b else None


def summary(c):
    by_scale={}
    for d in SCALES:
        key=str(d)+'/'
        m=c[key+'mixed'];pos=c[key+'pure_positive']
        row=dict(knots=c[key+'knots'],mixed=m,pure_positive=pos)
        for method in ('joint','independent'):
            k=key+method+'/'
            a,b=c[k+'positive_l1'],c[k+'negative_l1']
            row[method]=dict(
                aligned_l1=a+b,positive_l1=a,negative_l1=b,knots_l1=c[k+'knots_l1'],
                net_logit_offset_grad=b-a,adjoint_cancellation=1.-c[k+'knots_l1']/(a+b) if d>1 else 0.,
                mixed_down=c[k+'mixed_down'],mixed_up=c[k+'mixed_up'],
                mixed_down_fraction=ratio(c[k+'mixed_down'],m),
                pure_positive_up_fraction=ratio(c[k+'positive_up'],pos),
                mixed_l1=c[k+'mixed_l1'])
        row['positive_grad_independent_over_joint']=ratio(row['independent']['positive_l1'],row['joint']['positive_l1'])
        by_scale[str(d)]=row
    for row in by_scale.values():
        for field in ['aligned_l1','positive_l1','negative_l1','knots_l1']:
            row['joint'][field+'_over_fine']=ratio(row['joint'][field],by_scale['1']['joint'][field])
    return dict(positions=c['positions'],positive_positions=c['positive_positions'],by_scale=by_scale)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bench',required=True,type=Path,help='directory containing eva.json and fusion51/plan.json')
    p.add_argument('--csv-dir',type=Path,help='directory of TSB-AD-M CSV files')
    p.add_argument('--cache',type=Path,help='directory of original-view NPZ files')
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    root=args.bench.resolve()
    data=args.csv_dir or root/'benchmarks'/'TSB-AD-M'
    cache=args.cache or root/'fusion51'/'raw'/'eva'/'raw'
    rows=json.loads((root/'eva.json').read_bytes())
    ck=json.loads((root/'fusion51'/'plan.json').read_bytes())['checkpoint']
    assert len(rows)==len({r['file'] for r in rows})==180
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rec=list(ex.map(evaluate,[(root,data,cache,ck,r)for r in rows]))
    sums=Counter()
    for r in rec:
        sums.update(r['sums'])
    result=dict(checkpoint=ck,script_sha256=sha(Path(__file__)),external_scale=1,windows=2048,stride=512,
                native_input_rows=sum(r['n'] for r in rows),files=len(rec),
                replay_max_abs=max(r['replay_max_abs']for r in rec),
                **summary(sums),records=rec)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    pending=args.output.with_suffix('.partial')
    pending.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    pending.replace(args.output)
    print(json.dumps({k:v for k,v in result.items()if k!='records'},indent=2))


if __name__=='__main__':
    main()