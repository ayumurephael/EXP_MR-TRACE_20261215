"""Additional independent blocked recurrence and context checks, chosen with a source deletion test."""
from study50 import *
from iterate50 import combine,OPS,digest
def module(which):
    import importlib
    return importlib.import_module(which+'50')
def rulebook(which):
    return list(module(which).KEYS)
def matrix(x,z,keys):
    scores={}
    for group in ('state','walk'):
        names=[k for k in keys if k.startswith(group+'_')]
        if names:scores.update(dict(module(group).scores(x,z,names)))
    assert set(scores)==set(keys)
    return scores
def load(j):
    r,group=j
    path=D/'extra'/group/(name(r)+'.json')
    if path.exists():return read(path)
    z,b=raw('dev',r)
    variants=matrix(observations(r),z,rulebook(group))
    for k,v in variants.items():emit(candidate('extra_features',r,k),v)
    q=evaluate(r,'dev',dict(base=b,**variants))
    emit(path,q)
    return q
def scoreof(v):return min(v['source_gain'],v['gain'],v['worst_leave_source'])
def pick(rows,keys):
    res=sorted(rank(rows,keys),key=lambda a:(scoreof(a),criterion(a)),reverse=True)
    return dict(n=len(keys),top=res[0]['key'],result=next((v for v in res if scoreof(v)>0),None))
def panel(group,pool):
    rows=parallel(pool,load,[(r,group) for r in read('dev.json')])
    r=pick(rows,rulebook(group))
    print(group,r)
    emit(D/'extra'/(group+'.json'),r)
    return r
def mixrow(j):
    r,pairs=j
    _,b=raw('dev',r)
    bank={'base':b}
    out={'base':b}
    for key,(l,h,op) in pairs.items():
        for k in (l,h):
            if k not in bank:
                bank[k]=np.load(candidate('extra_features',r,k))
        out[key]=combine(bank[l],bank[h],op)
        bank[key]=out[key]
    return evaluate(r,'dev',out)
def plan(pool):
    stages=[panel(k,pool) for k in ['state','walk']]
    left,right=[s['top'] for s in stages]
    pairs={}
    for i,(l,h) in enumerate([(left,right),('base',left),('base',right)]):
        for op in OPS:
            pairs[f'mix_{i}_{op}']=[l,h,op]
    keep={};allkeys=list(pairs)
    for depth in range(1,4):
        data=parallel(pool,mixrow,[(r,pairs) for r in read('dev.json')])
        stats=pick(data,allkeys)
        improved=stats['result'] and scoreof(stats['result'])>max([scoreof(v['result']) for v in stages if v['result']]+[0])
        stages.append(stats)
        if not improved:break
        a=stats['top'];allkeys=[]
        if depth<3:
            for i,k in enumerate(('base',left,right)):
                for op in ['mean','both','tail','rms']:
                    name1=f'd{depth}_{i}_{op}'
                    allkeys.append(name1);pairs[name1]=[k,a,op]
    selected=[s['result'] for s in stages if s['result']]
    chosen=max(selected,key=lambda a:(scoreof(a),criterion(a)))['key'] if selected else None
    def trace(k):
        if k not in pairs or k in keep:return
        for w in pairs[k][:2]:trace(w)
        keep[k]=pairs[k]
    for it in selected:trace(it['key'])
    needed={v['key'] for v in selected}|{x for v in keep.values() for x in v[:2]}
    inputs=sorted(needed-{'base'}-set(keep))
    stamps={**digest(),**{f:sha(f) for f in ('state50.py','walk50.py','rescue50.py')}}
    lock=dict(checkpoint=ckcheck()['checkpoint'],sha=stamps,selected=selected,pairs=keep,inputs=inputs,champion=chosen,counts=[s['n'] for s in stages],when=now())
    emit(D/'extra-lock.json',lock)
    print('locked',chosen,lock['counts'])
    return lock
def describe(lock,k):
    d=[]
    def add(key):
        if key=='base':return
        if key not in lock['pairs']:
            d.append(key+'　'+module(key.split('_')[0]).describe(key))
        else:
            a,b,op=lock['pairs'][key]
            add(a);add(b)
            d.append(key+'　取 '+a+' 和 '+b+'。'+('计算两者算术均值。' if op=='raw' else '分别取时间中秩得 a 和 b。'+R._OP[op]))
    add(k)
    return '\n\n'.join(dict.fromkeys(d))
def verify(j):
    r,lock=j
    dest=D/'extra'/'eval'/(name(r)+'.json')
    if dest.exists():return read(dest)
    z,b=raw('eva',r)
    bank=dict(base=b,**matrix(observations(r),z,lock['inputs']))
    for key,(a,h,op) in lock['pairs'].items():bank[key]=combine(bank[a],bank[h],op)
    val=evaluate(r,'eva',dict(base=b,**{v['key']:bank[v['key']] for v in lock['selected']}))
    emit(dest,val);return val
def main():
    data_check()
    with ProcessPoolExecutor(24) as pool:
        if len(sys.argv)>1:return panel(sys.argv[1],pool)
        p=D/'extra-lock.json'
        lock=read(p) if p.exists() else plan(pool)
        assert all(sha(f)==s for f,s in lock['sha'].items())
        results=[]
        if lock['selected']:
            vals=parallel(pool,verify,[(r,lock) for r in read('eva.json')])
            for item in lock['selected']:
                k=item['key'];v=summary(vals,k)
                print('verified',k,v['score'])
                if v['gain']>0:
                    v['pairs']=[[r['file'],r['scores'][k],r['scores']['base']] for r in vals]
                    results.append(dict(dev=item,eva=v,formula=describe(lock,k)))
        emit(D/'extra-public.json',dict(locked=lock['when'],sha=sha(p),methods=results,count=len(lock['selected']),counts=lock['counts'],champion=lock['champion'],finished=now()))
if __name__=='__main__':main()
