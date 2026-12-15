"""A fixed sequence of development-only tournaments. Sealed policies before paired Eva runs."""
from study50 import *
import neural50 as N,advanced50 as A,texture50 as T
from gpu50 import KINDS
CPU=['classic1','classic2','classic3','advanced','texture']
HASHFILES=['gpu50.py','study50.py','iterate50.py','advanced50.py','neural50.py','neural_views.py','exploration_rules.py','texture50.py','metric_tiles.py','detector.py','a100.py','explore.py','base.py']
OPS=('mean','both','tail','rms','harmonic','raw')
def digest():return {f:sha(f) for f in HASHFILES}
def combine(a,b,op):
    if op=='raw':return (a+b)/2.
    return R._fuse(op,R._rank(a),R._rank(b))
def fusion_job(j):
    r,combos,tag=j
    out=D/'dev'/tag/(name(r)+'.json')
    token=hashlib.sha256(json.dumps([combos,r,digest()]).encode()).hexdigest()
    if out.exists() and read(out)['token']==token:return read(out)
    z,b=raw('dev',r)
    data={'base':b}
    def get(k):
        if k=='base':return b
        if k not in data:
            data[k]=np.load(candidate('dev_gpu' if k in KINDS else 'features',r,k))
        return data[k]
    generated={key:combine(get(l),get(h),op) for key,(l,h,op) in combos.items()}
    for k,s in generated.items():emit(candidate('features',r,k),s)
    v=evaluate(r,'dev',dict(base=b,**generated))
    v.update(token=token);emit(out,v);return v
def blend(pool,tag,pairs,spec):
    combos={}
    for i,(a,b,ops) in enumerate(pairs):
        if a==b:continue
        for op in ops:combos[f'{tag}_{i}_{op}']=[a,b,op]
    if not combos:return None
    jobs=[(r,combos,tag) for r in read('dev.json')]
    rows=parallel(pool,fusion_job,jobs)
    tab=rank(rows,list(combos))
    rec=dict(tag=tag,family='blend',ranking=tab,selected=select(tab))
    emit(D/'rounds'/(tag+'.json'),rec)
    print(tag,len(combos),[(v['key'],v['gain'],v['source_gain']) for v in tab[:2]])
    for k,v in combos.items():spec[k]=['blend',*v]
    return rec
def flatten(spec,keys):
    found={}
    def add(k):
        if k=='base' or k in found:return
        v=spec[k]
        if v[0]=='blend':add(v[1]);add(v[2])
        found[k]=v
    for k in keys:add(k)
    return found
def brief(recs):
    return [dict(tag=r['tag'],count=len(r['ranking']),winner=r['selected']) for r in recs]
def best(recs):
    v=[r['selected'] for r in recs if r and r['selected']]
    return max(v,key=criterion) if v else None
def seal(tag,recs,spec,send):
    sel=[r['selected'] for r in send if r and r['selected']]
    winner=best(recs)
    graph=flatten(spec,[v['key'] for v in sel])
    kinds=[k for k in graph if graph[k][0]=='gpu']
    obj=dict(when=now(),sha=digest(),checkpoint=ckcheck()['checkpoint'],rounds=brief(recs),graph=graph,kinds=kinds,selected=sel,champion=winner['key'] if winner else None)
    p=D/(tag+'.json')
    if p.exists():
        old=read(p)
        assert {**old,'when':''}=={**obj,'when':''},'policy changed, refusing to overwrite'
        return old
    emit(p,obj);return obj
def cpu_policy(pool):
    while not all((D/'rounds'/(t+'.json')).exists() for t in CPU):time.sleep(5)
    recs=[read(D/'rounds'/(t+'.json')) for t in CPU]
    spec={it['key']:[r['family']] for r in recs for it in r['ranking']}
    a=best(recs[:3]);p=[]
    if a:
        for q in recs[3:]:
            if q['selected']:p.append((a['key'],q['selected']['key'],OPS[:-1]))
    if p:recs.append(blend(pool,'feedback',p,spec))
    obj=seal('independent',recs,spec,recs)
    emit(D/'devbrief.json',brief(recs))
    return recs,spec,obj
def dev_policy(pool):
    recs,spec,cpu=cpu_policy(pool)
    for k in KINDS:spec[k]=['gpu']
    rows=read('dev.json')
    while True:
        ready=sum(candidate('dev_gpu',r,k).exists() for r in rows for k in KINDS)
        emit(D/'progress.json',dict(stage='dev',ready=ready,need=len(KINDS)*len(rows),at=now()))
        if ready==len(rows)*len(KINDS):break
        time.sleep(20)
    pairs=[('base',k,OPS) for k in KINDS]
    signals=blend(pool,'input',pairs,spec)
    chosen=best(recs)
    added=[signals]
    if chosen:
        # Compare each new view with the same single CPU leader, never with an Eva winner.
        pairs=[(chosen['key'],k,('mean','both','tail')) for k in KINDS]
        added.append(blend(pool,'joint',pairs,spec))
    if best(added):
        key=best(added)['key']
        p=[('base',key,('mean','both','tail'))]
        if chosen:p.append((chosen['key'],key,('mean','both','tail')))
        added.append(blend(pool,'refine',p,spec))
    lock=seal('lock',recs+added,spec,added)
    emit(D/'devbrief.json',brief(recs+added))
    return lock
def infer(graph,x,z,b,ext):
    d={'base':b}
    for family in ('classic','advanced','texture'):
        keys=[k for k,v in graph.items() if v[0]==family]
        if keys:d.update(cpu_rules(family,x,z,keys))
    d.update(ext)
    for k,v in graph.items():
        if v[0]=='blend':d[k]=combine(d[v[1]],d[v[2]],v[3])
    return d
def describe(graph,key):
    desc=[]
    for k,v in flatten(graph,[key]).items():
        f=v[0]
        if f=='classic':text=R.describe(k)
        if f=='advanced':text=A.describe(k)
        if f=='texture':text=T.describe(k)
        if f=='gpu':
            text=N.describe(k) if k!='long' else '对完整序列使用 64 倍块均值。依次尝试再翻倍，若新倍率 d 满足 2048d≤2T 则加入，超过时停止。每个倍率均走与 B 相同的滑动推理与块中心还原，再将所有新增倍率的 Softplus 等权平均。'
        if f=='blend':
            a,b,op=v[1:]
            text=(f'输入为 {a} 与 {b}。'+('以原值算术平均。' if op=='raw' else '两条分数分别在整段上取中秩 R，得 a 和 b。'+R._OP[op]))
        desc.append(k+'　'+text)
    return '\n\n'.join(desc)
def eva(j):
    row,obj,token,tag=j
    p=D/'evaluation'/tag/(name(row)+'.json')
    if p.exists() and read(p)['token']==token:return read(p)
    x=observations(row);z,b=raw('eva',row)
    ext={k:np.load(candidate('eva_gpu',row,k)) for k in obj['kinds']}
    d=infer(obj['graph'],x,z,b,ext)
    picked={'base':b,**{v['key']:d[v['key']] for v in obj['selected']}}
    result=evaluate(row,'eva',picked)
    result['token']=token;emit(p,result)
    return result
def apply(pool,tag):
    p=D/(tag+'.json')
    while not p.exists():time.sleep(5)
    lock=read(p)
    assert lock['sha']==digest() and lock['checkpoint']==ckcheck()['checkpoint']
    token=sha(p)
    keys=[v['key'] for v in lock['selected']]
    out=[]
    if keys:
        rows=read('eva.json')
        pending={r['file']:r for r in rows}
        futures=[];by={}
        while pending or futures:
            for f,r in list(pending.items()):
                if all(candidate('eva_gpu',r,k).exists() for k in lock['kinds']):
                    futures.append(pool.submit(eva,(r,lock,token,tag)));pending.pop(f)
            for ft in list(futures):
                if ft.done():
                    val=ft.result();by[val['file']]=val;futures.remove(ft)
            print(now(),tag,len(by),len(pending))
            emit(D/('progress-'+tag+'.json'),dict(stage=tag,ready=len(by),need=len(rows),at=now()))
            if pending or futures:time.sleep(10)
        vals=[by[r['file']] for r in rows];assert len(vals)==180
        for v in lock['selected']:
            k=v['key']
            s=summary(vals,k)
            print('paired',k,s['score'],s['gain'])
            if s['gain']<=0:continue
            s['pairs']=[[r['file'],r['scores'][k],r['scores']['base']] for r in vals]
            out.append(dict(dev=v,eva=s,formula=describe(lock['graph'],k)))
    record=dict(sha=token,methods=out,locked=lock['when'],count=len(keys),finished=now())
    emit(D/('verified-'+tag+'.json'),record)
    return record
def release():
    while not (D/'verified-independent.json').exists():time.sleep(5)
    cpu=read(D/'verified-independent.json')
    emit(D/'release.json',dict(first=cpu,final=False))
    while not (D/'verified-lock.json').exists():time.sleep(10)
    final=read(D/'verified-lock.json')
    policy=read(D/'lock.json')
    methods=cpu['methods']+final['methods']
    head=next((m['eva']['score'] for m in methods if m['dev']['key']==policy['champion']),0)
    record=dict(first=cpu,second=final,champion=policy['champion'],confirmed=head>.5,final=True)
    emit(D/'release.json',record)
    msg='预先选定的方案已超过 50%。' if head>.5 else '本轮开发集首选未在 180 条正式序列上证实超过 50%。不按正式成绩重新选择参数。'
    state(msg,True,confirmed=head>.50)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='release':release()
    elif mode=='dev':
        with ProcessPoolExecutor(12) as ex:dev_policy(ex)
    else:
        with ProcessPoolExecutor(32) as ex:apply(ex,mode)
