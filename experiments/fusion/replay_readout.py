"""Reproduce any of the frozen MR-TRACE combinations on unlabeled inputs.

Use one fixed (mode, operator, reducer) tuple for the entire benchmark.
The tuple is the 'key' in fusion51/status.json. No evaluator imports are needed.
"""
import numpy as np
import branch_normalize as bn
import fusion_pair as fp
import fusion_balance as fb
from fusion_ops import DIMS,merge,clock,aligned,pool,sp,reduce

def combine(raw,increment,n,key):
    """Both packets contain w1,w2,...,w32 in branch_dump window layout."""
    m,i,j=key
    inside=other='mean'
    a=b='mean'
    pair='rms'
    if m in ('mix','raw','mix4','delta','delta4','both','both4'):
        if m not in ('delta','delta4'):inside,a=i,j
        if m in ('delta','delta4','both','both4'):other,b=i,j
        if m.endswith('4'):pair='l4'
    elif m=='joint':(a,b),pair=i.split('/'),j
    elif m=='pair':a,pair=i,j
    elif m=='cross':inside=i
    elif m=='earlymax':inside=other='max'
    elif m not in ('cal','calmix','early','balance'):raise KeyError(m)
    if m in ('cal','calmix'):
        arrays=[]
        for d in DIMS:
            centers=clock(n,d,'raw')
            z=np.stack([np.interp(np.arange(n),centers,q) for q in merge(raw['w'+str(d)][...,:3],len(centers)).T])
            arrays.append(bn.calibrate(z)[i])
        if j=='trim':v=(sum(arrays)-np.min(arrays,axis=0)-np.max(arrays,axis=0))/4
        elif j=='rms':v=np.sqrt(sum(q*q for q in arrays)/6)
        elif j=='mean':v=sum(arrays)/6.
        else:raise KeyError(j)
        if m=='cal':return v
    else:
        z=aligned(raw,n,'raw',inside)
        v=pool(z,[a])[a]
        if m=='raw':return v
    h=aligned(increment,n,'increment',other)
    if m in ('early','earlymax'):
        return reduce(np.stack([fp.combine(sp(x),sp(y))[i]for x,y in zip(z,h)]),j)
    q=pool(h,[b])[b]
    if m in ('balance','cross'):
        stat,method=(i,j)if m=='balance' else j.split('/')
        return fb.blends(fb.estimators(z)[stat],q)[method]
    return fp.combine(v,q)[pair]

def infer(branch_reader,x,key):
    """Input x is [T,C]. Supply the evaluator's frozen BranchReader."""
    import torch
    from detector import block_view
    from neural50 import _grid
    x=np.ascontiguousarray(x,dtype='float32')
    if x.ndim!=2 or not x.shape[0] or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError('expected finite nonempty [T,C] observations')
    raw={};inc={}
    with torch.inference_mode():
        for d in DIMS:raw['w'+str(d)]=branch_reader.windows(block_view(x,d)[0])
        if key[0] not in ('cal','raw'):
            for d in DIMS:inc['w'+str(d)]=branch_reader.windows(_grid(x,d,'increment')[0])
    return combine(raw,inc,len(x),key)

def check():
    # Test all readout families on a real input, without selecting a winning output.
    from fusion_eval import loadpack,output,grade,grade_many,read,D
    from pathlib import Path
    row=next(r for r in read('eva.json') if r['file'].startswith('016_'))
    raw=loadpack('eva','raw',row);inc=loadpack('eva','increment',row)
    trials={};target={}
    for stage in ('outer','raw','extra','pair','twin','joint','order','balance','cross'):
        path=output(stage,'eva',row) if stage!='balance' else D/'balance-scores/eva'/(Path(row['file']).stem+'.json')
        data=read(path)['data']
        for mode in data:
            keys=[(i,j) for i,v in data[mode].items()for j in v]
            for k in sorted(set([0,len(keys)-1,*np.linspace(0,len(keys)-1,10,dtype=int)])):
                i,j=keys[k];key=mode,i,j
                trials[key]=combine(raw,inc,row['n'],key)
                target[key]=data[mode][i][j]
    y,w=grade.observed(row)
    result=grade_many(y,trials,w)
    err=max(abs(result[k]-v)for k,v in target.items())
    assert err<1e-9,err
    print(len(target),'replay controls; max absolute error',err)
if __name__=='__main__':check()
