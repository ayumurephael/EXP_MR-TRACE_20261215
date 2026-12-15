"""Independent audit of long and short cases. Locked on development data only."""
from study50 import *
import lasting50 as L
def dev(r):
    p=D/'duration-dev'/(name(r)+'.json')
    if p.exists():return read(p)
    z,b=raw('dev',r)
    d=evaluate(r,'dev',dict(base=b,**L.scores(z)))
    y,w=grade.observed(r)
    d['median']=float(np.median([h-l+1 for l,h in basic_metricor().range_convers_new(y)]))
    emit(p,d)
    return d
def lock_it(ex):
    rows=sorted(parallel(ex,dev,read('dev.json')),key=lambda r:(r['median'],r['file']))
    bank=[]
    for group in ('open','cred','pair'):
        methods=[]
        for k in L.OPS:
            if not k.startswith(group):continue
            v=summary(rows,k);v.update(short=summary(rows[:6],k)['gain'],long=summary(rows[6:],k)['gain'])
            methods.append(v)
        # Each family nominates the most balanced method and a longer-duration alternative.
        for orderby in [lambda v:min(v['short'],v['long'],v['source_gain']),lambda v:min(v['long'],v['gain'])]:
            good=[v for v in methods if v['gain']>0 and v['source_gain']>0 and v['long']>0]
            if good:
                q=max(good,key=lambda v:(orderby(v),criterion(v)))
                if q not in bank:bank.append(q)
    hero=max(bank,key=lambda v:(min(v['short'],v['long'],v['source_gain']),criterion(v))) if bank else None
    return dict(when=now(),checkpoint=ckcheck()['checkpoint'],selected=bank,champion=hero['key'] if hero else None,
                sha={k:sha(k) for k in ('lasting50.py','lasting_eval50.py','study50.py','metric_tiles.py','exploration_rules.py')},count=len(L.OPS))
def test(j):
    r,t=j
    p=D/'duration-eva'/(name(r)+'.json')
    if p.exists():return read(p)
    z,b=raw('eva',r)
    s=L.scores(z)
    d=evaluate(r,'eva',dict(base=b,**{v['key']:s[v['key']] for v in t}))
    emit(p,d);return d
if __name__=='__main__':
    data_check()
    p=D/'lasting-lock.json'
    with ProcessPoolExecutor(26) as ex:
        if not p.exists():emit(p,lock_it(ex))
        meta=read(p);assert all(sha(k)==s for k,s in meta['sha'].items())
        chosen=meta['selected'];print('locked',[(v['key'],v['gain'],v['short'],v['long']) for v in chosen])
        results=[]
        if chosen:
            vals=parallel(ex,test,[(r,chosen) for r in read('eva.json')])
            for item in chosen:
                k=item['key'];v=summary(vals,k)
                print(k,v['score'])
                if v['gain']>0:
                    v['pairs']=[[r['file'],r['scores'][k],r['scores']['base']] for r in vals]
                    results.append(dict(dev=item,eva=v,formula=L.describe(k)))
        emit(D/'lasting-public.json',dict(locked=meta['when'],sha=sha(p),methods=results,count=len(chosen),total=meta['count'],champion=meta['champion'],finished=now()))
