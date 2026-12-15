"""Adaptive forward selection entirely on dev. Evaluation sees just one sealed expression."""
from rescue50 import *
from iterate50 import cpu_rules,flatten,describe as desc
import itertools
def ops(a,h,b):
    # Empirical quantile transport fixes calibration issues without choosing a label threshold.
    ra,rh=R._rank(a),R._rank(h)
    if np.ptp(h)==0:
        aligned=np.full(len(b),np.median(b))
    else:
        aligned=np.interp(rh,(np.arange(len(b))+.5)/len(b),np.sort(b))
    positive=abs(ra-rh)
    yield 'union',np.maximum(a,aligned)
    yield 'blend',(a+aligned)/2
    yield 'mutual',np.sqrt(a*aligned)
    yield 'support',a*(1+rh)
    yield 'local',a+aligned*positive
    yield 'rescue',a+aligned*(1-ra)
    yield 'confirm',a*(1-positive)
    yield 'weighted',a*(1-positive)+positive*aligned
TEXT={'union':'逐点取 max(A,Q)','blend':'(A+Q)/2','mutual':'√(A Q)','support':'A×(1+R(H))','local':'A+Q D','rescue':'A+Q(1−R(A))','confirm':'A(1−D)','weighted':'A(1−D)+D Q'}
def shortlist():
    # Files created only by dev panel calls. Include all families, not evaluation winners.
    names={}
    for g in ['classic1','advanced','texture']:
        top=read(D/'rounds'/(g+'.json'))
        k=max(top['ranking'],key=lambda t:(scoreof(t),criterion(t)))['key']
        names[k]=top['family']
    for g in ['walk','state']:
        k=read(D/'extra'/(g+'.json'))['top']
        names[k]=g
    return names
def devjob(j):
    r,seq,key,g=j
    _,base=raw('dev',r)
    def get(k,t):return np.load(candidate('extra_features' if t in ('walk','state') else 'features',r,k))
    v=base
    for t,h,how in seq:v=dict(ops(v,get(h,t),base))[how]
    d={key+'-'+op:s for op,s in ops(v,get(key,g),base)}
    return evaluate(r,'dev',dict(base=base,**d))
def development():
    stamp=shortlist()
    seq=[];best_stat=0;best=None;counts=[]
    with ProcessPoolExecutor(30) as pool:
        rows=read('dev.json')
        while stamp:
            alljobs=[(r,seq,key,t) for r in rows for key,t in stamp.items()]
            vals=parallel(pool,devjob,alljobs)
            scores=[]
            for i,k in enumerate(stamp):
                res=vals[i::len(stamp)]
                for op in TEXT:
                    stat=summary(res,k+'-'+op)
                    scores.append((scoreof(stat),criterion(stat),k,op,stat))
            a,_,k,op,stat=max(scores)
            counts.append(len(scores))
            print('development',a,k,op)
            if a<=best_stat:break
            seq.append([stamp.pop(k),k,op]);best=stat;best_stat=a
            if best['score']>.50:break
    return dict(seq=seq,champion=best['key'] if best else None,best=best,counts=counts,checkpoint=ckcheck()['checkpoint'],when=now(),sha={**digest(),**{k:sha(k) for k in ['rescue50.py','state50.py','walk50.py','forward50.py']}})
def predict(x,z,seq):
    b=sum(np.logaddexp(0.,q) for q in z)/6.
    a=b
    for family,k,op in seq:
        src=matrix(x,z,[k]) if family in ('state','walk') else cpu_rules(family,x,z,[k])
        a=dict(ops(a,src[k],b))[op]
    return a
def formula(seq):
    intro='先令 A=B，B 为原六尺度分数。每轮只用一条新规则 H。对 B 从小到大排序，第 i 个点的坐标为 (i−0.5)/T，i 从 1 开始。Q 是在 R(H) 处对排序后 B 的线性插值。若 H 恒定则 Q 取 B 的中位数。D=|R(A)−R(H)|，R 为全时段中秩百分比。每轮保持 B 不变。'
    body=[intro]
    for i,(g,k,op) in enumerate(seq,1):
        s=module(g).describe(k) if g in ('state','walk') else desc({k:[g]},k)
        body.append(f'第 {i} 轮用 {k} 得到 H。'+s+' 更新 A 为 '+TEXT[op]+'。')
    return '\n\n'.join(body)+' 以最后一轮 A 作为输出。'
def verify_one(j):
    r,lock=j
    dest=D/'forward'/(name(r)+'.json')
    if dest.exists():return read(dest)
    x=observations(r);z,b=raw('eva',r)
    a=predict(x,z,lock['seq'])
    v=evaluate(r,'eva',{'base':b,lock['champion']:a})
    emit(dest,v);return v
if __name__=='__main__':
    data_check()
    p=D/'forward-lock.json'
    if not p.exists():emit(p,development())
    lock=read(p);assert all(sha(k)==s for k,s in lock['sha'].items())
    results=[]
    if lock['champion']:
        with ProcessPoolExecutor(24) as pool:
            vals=parallel(pool,verify_one,[(r,lock) for r in read('eva.json')])
        k=lock['champion']
        v=summary(vals,k)
        if v['gain']>0:
            v['pairs']=[[r['file'],r['scores'][k],r['scores']['base']] for r in vals]
            results.append(dict(dev=lock['best'],eva=v,formula=formula(lock['seq'])))
    emit(D/'forward-public.json',dict(locked=lock['when'],sha=sha(p),methods=results,count=int(bool(lock['champion'])),counts=lock['counts'],champion=lock['champion'],finished=now()))
