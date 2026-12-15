"""Fixed development validation for neural evidence transfer. Depends on the chosen input, never on its Eva score."""
from study50 import *
import neural50,state50
from iterate50 import digest
def rules(b,a,u):
    # Convert auxiliary ranks to the baseline scale via quantiles.
    n=len(b); rb=R._rank(b);ra=R._rank(a)
    q=np.interp(ra,(np.arange(n)+.5)/n,np.sort(b))
    # posterior, equal priors on views; bounded agreement coefficient
    p=1-np.exp(-b);h=1-np.exp(-a)
    align=max(0.,np.mean((ra-.5)*(rb-.5)))/max(1.e-12,np.sqrt(np.mean((ra-.5)**2)*np.mean((rb-.5)**2)))
    conf=1-np.abs(rb-ra)
    gates=dict(scale=align,local=conf,odds=h,restrict=h*(1-p),joint=align*conf,rare=ra*(1-rb),event=h*ra)
    out={}
    for tag,w in gates.items():
        out['aux_'+tag]=(b+w*q)/(1+w)
        out['uplift_'+tag]=b+w*np.maximum(q-b,0)
        out['struct_'+tag]=u*(b+w*q)/(1+w)
    return out
def aux(split,r,kind):
    x=observations(r)
    z,b=raw(split,r)
    a=np.load(candidate(split+'_gpu',r,kind))
    key='state_transfer'
    u=dict(state50.scores(x,z,[key]))[key]
    u=np.divide(u,b,where=b>0,out=np.ones_like(b))
    return b,rules(b,a,u)
def calc(j):
    split,r,kind,keys=j
    p=D/('safe-'+split)/(name(r)+'.json')
    if p.exists():return read(p)
    b,d=aux(split,r,kind)
    v=evaluate(r,split,dict(base=b,**(d if not keys else {k:d[k] for k in keys})))
    if split=='dev':
        y,_=grade.observed(r)
        v['median']=float(np.median([h-l+1 for l,h in basic_metricor().range_convers_new(y)]))
    emit(p,v);return v
def work(pool):
    first=read(D/'lock.json')
    # The neural view was selected by independent development. No evaluation table is opened.
    assert first['kinds']==['increment'] and first['sha']==digest()
    k=first['kinds'][0];p=D/'safe-lock.json'
    if not p.exists():
        rows=parallel(pool,calc,[('dev',r,k,None) for r in read('dev.json')])
        rows.sort(key=lambda r:(r['median'],r['file']))
        chosen=[]
        for family in ['aux','uplift','struct']:
            rank=[]
            for key in rows[0]['scores']:
                if not key.startswith(family+'_'):continue
                a=summary(rows,key)
                a['short']=summary(rows[:6],key)['gain'];a['long']=summary(rows[6:],key)['gain']
                a['min_gain']=min(a['short'],a['long'],a['gain'],a['source_gain'],a['worst_leave_source'])
                if min(a['gain'],a['source_gain'])>0:rank.append(a)
            if rank:chosen.append(max(rank,key=lambda a:(a['min_gain'],criterion(a))))
        head=max(chosen,key=lambda a:(a['min_gain'],criterion(a)))['key'] if chosen else None
        stamp={**digest(),**{key:sha(key) for key in ('safeview50.py','state50.py')}}
        emit(p,dict(when=now(),sha=stamp,selected=chosen,champion=head,checkpoint=ckcheck()['checkpoint'],kind=k))
    lock=read(p)
    assert all(sha(f)==v for f,v in lock['sha'].items())
    keys=[v['key'] for v in lock['selected']]
    print('locked',keys)
    results=[]
    if keys:
        remaining={r['file']:r for r in read('eva.json')};futures=[]
        while remaining:
            for fn,r in list(remaining.items()):
                if candidate('eva_gpu',r,k).exists():
                    futures.append(pool.submit(calc,('eva',r,k,keys)));remaining.pop(fn)
            if remaining:time.sleep(18)
        data=[ft.result() for ft in futures]
        data.sort(key=lambda r:r['file'])
        assert len(data)==180
        for a in lock['selected']:
            key=a['key'];v=summary(data,key)
            if v['gain']>0:
                v['pairs']=[[r['file'],r['scores'][key],r['scores']['base']] for r in data]
                results.append(dict(dev=a,eva=v,formula=describe(k,key)))
    emit(D/'safe-public.json',dict(count=len(keys),methods=results,sha=sha(p),locked=lock['when'],champion=lock['champion'],finished=now()))
def describe(kind,key):
    prefix=neural50.describe(kind)
    family,tag=key.split('_')
    op={'scale':'ρ','local':'c','odds':'h','restrict':'h(1−p)','joint':'ρc','rare':'R(A)(1−R(B))','event':'hR(A)'}[tag]
    expr={'aux':'(B+wQ)/(1+w)','uplift':'B+w max(Q−B,0)','struct':'U(B+wQ)/(1+w)'}[family]
    text=prefix+'\n\nB 为六倍率原分数，A 为上述新视图。R 为完整时间轴中秩。将 A 的中秩插值到从小到大排序的 B 上，第 i 项坐标为 (i−0.5)/T，得到 Q。令 p=1−exp(−B)，h=1−exp(−A)，c=1−|R(B)−R(A)|。ρ 为两条中秩曲线的非负相关系数，负值置零，相关分母为两条中心化秩的均方根之积，至少 10⁻¹²。取 w='+op+'，输出 '+expr+'。'
    if family=='struct':text+='\n\nU 取下面规则的输出除以 B，B 为零时按 1 处理。'+state50.describe('state_transfer')
    return text
if __name__=='__main__':
    data_check()
    with ProcessPoolExecutor(16) as ex:work(ex)
