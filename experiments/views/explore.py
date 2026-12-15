"""Fixed development-only policy. Evaluation can trigger it, never choose its rule or step."""
from __future__ import annotations
import os,sys,json,time,math,traceback,itertools,datetime
from concurrent.futures import ProcessPoolExecutor
import base
from base import HERE,taskdir,sha,read,emit,np,observations
import exploration_rules as R
import neural_views as NV
from metric_tiles import volume
from pathlib import Path
D=HERE/'explore'
STEPS=(16000,20000,24000)
MODES={'16':(16000,),'20':(20000,),'24':(24000,),'avg':STEPS}
def state(message,done=False,**kw):
    emit(D/'status.json',dict(message=message,done=done,at=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw))
    print(message,flush=True)
def data_check():
    audit=read('disjoint.json')
    hashes=[]
    for split,n in [('dev',12),('eva',180)]:
        files=read(split+'.json'); assert len(files)==n
        assert all(audit[r['file']][0]==r['source_sha'] for r in files)
        hashes.append({audit[r['file']][1] for r in files})
    assert not hashes[0]&hashes[1]
def label(r):
    import pandas as pd
    f=base.DATA/'TSB-AD-M'/r['file']
    t=pd.read_csv(f).dropna()
    y=t.Label.to_numpy(dtype=int)
    assert set(y)=={0,1} and len(y)==r['n']
    return y,int(period(t.drop(columns='Label').iloc[:,:1].to_numpy(dtype=np.float64),rank=1))
def cached(split,row,step):
    name=Path(row['file']).stem
    with np.load(taskdir('mr',step,split)/'scores'/(name+'.npz')) as a:
        assert str(a['source'])==row['source_sha'] and int(a['step'])==step
        assert str(a['checkpoint'])==read(HERE/'weights'/f'mr{step}.json')['checkpoint']
        n=row['n'];z=[]
        for d in R.SCALES:
            l=np.arange(0,n,d)
            z.append(np.interp(np.arange(n),(l+np.minimum(l+d,n)-1)*.5,a['z'+str(d)]))
        scores=a['score']
        assert np.array_equal(sum(np.logaddexp(0.,v) for v in z)/6.,scores)
    return np.stack(z)
def evaluate(job):
    split,name,row,mode,keys=job
    p=D/'receipts'/split/name/(Path(row['file']).stem+'.json')
    token=hashlib.sha256(json.dumps([row,mode,keys,RULESHA]).encode()).hexdigest()
    if p.exists():
        past=read(p)
        if past['token']==token:return past
    x=observations(row)
    z=sum(cached(split,row,k) for k in MODES[mode])/len(MODES[mode])
    predictions=dict(R.scores(x,z,[R.BASE,*keys]))
    y,w=label(row)
    grader=basic_metricor()
    vs={k:float(volume(grader,y,s,w)[-1]) for k,s in predictions.items()}
    assert all(math.isfinite(v) and 0<=v<=1.0000001 for v in vs.values())
    if split=='eva' and mode!='avg':
        anchor=read(taskdir('mr',MODES[mode][0])/'rows'/(p.stem+'.json'))['metrics']['VUS-PR']
        if abs(vs[R.BASE]-anchor)>1e-8:raise ValueError('baseline mismatch '+p.stem)
    d=dict(token=token,source=read('disjoint.json')[row['file']][2],file=row['file'],scores=vs)
    emit(p,d);return d
def panel(pool,split,name,mode,keys):
    rows=read(split+'.json')
    jobs=[(split,name,r,mode,keys) for r in rows]
    return list(pool.map(evaluate,jobs))
def summary(rows,key,ref=None):
    ref=rows if ref is None else ref
    assert [r['file'] for r in rows]==[r['file'] for r in ref]
    x=np.array([r['scores'][key] for r in rows])
    b=np.array([r['scores'][R.BASE] for r in ref])
    diff=x-b;g=np.array([r['source'] for r in rows])
    by={k:float(diff[g==k].mean()) for k in sorted(set(g.tolist()))}
    stable=min(float(diff[g!=k].mean()) for k in by)
    return dict(key=key,n=len(x),score=float(x.mean()),base=float(b.mean()),gain=float(diff.mean()),
                source_gain=float(np.mean(list(by.values()))),worst_leave_source=stable,
                win=int((diff>1e-10).sum()),lose=int((diff< -1e-10).sum()),by_source=by)
def criterion(x):
    # Maximize the smaller of file and source gains. Use worst deletion for ties.
    return (min(x['gain'],x['source_gain']),x['worst_leave_source'],x['score'],x['key'])
def neural_panel(split,mode,selected=None):
    """A fresh sensor-wise measurement for each coarse sample, inferred before the label join."""
    from detector import Reader
    import torch,gc
    step=MODES[mode][0]
    ck=HERE/'weights'/f'mr{step}.pt'
    predictor=Reader(ck,'mr')
    assert predictor.sha==read(ck.with_suffix('.json'))['weights']
    keys=[selected] if selected else ['input.'+kind+'.'+op for kind in NV.KINDS for op in ('average','rank','or','both')]
    out=[]
    for row in read(split+'.json'):
        dest=D/'receipts'/split/'neural'/(Path(row['file']).stem+'.json')
        token=hashlib.sha256(json.dumps([RULESHA,mode,keys,row]).encode()).hexdigest()
        if dest.is_file() and read(dest).get('token')==token:
            out.append(read(dest));continue
        x=observations(row)
        b=sum(np.logaddexp(0.,v) for v in cached(split,row,step))/6.
        pred={R.BASE:b}
        for kind in sorted({k.split('.')[1] for k in keys}):
            a=NV.signal(predictor,x,kind)
            for k in keys:
                _,f,op=k.split('.')
                if f==kind:pred[k]=NV.blend(a,b,op)
        y,w=label(row)
        grader=basic_metricor()
        vs={k:float(volume(grader,y,s,w)[-1]) for k,s in pred.items()}
        assert all(math.isfinite(v) and 0<=v<=1.0000001 for v in vs.values())
        if split=='eva':
            check=read(taskdir('mr',step)/'rows'/dest.name)['metrics']['VUS-PR']
            assert abs(vs['base']-check)<1e-8
        d=dict(token=token,source=read('disjoint.json')[row['file']][2],file=row['file'],scores=vs)
        emit(dest,d);out.append(d)
    predictor.clear();del predictor;gc.collect();torch.cuda.empty_cache()
    return out
def choose(pool):
    # No evaluation data are accessed inside this function.
    anchors={}
    for mode in MODES:
        a=panel(pool,'dev','anchor-'+mode,mode,[])
        avg=summary(a,R.BASE)['score']
        src=np.mean([np.mean([r['scores'][R.BASE] for r in a if r['source']==k]) for k in sorted(set(r['source'] for r in a))])
        anchors[mode]=float((avg+src)/2.)
    single=max(('16','20','24'),key=lambda k:anchors[k])
    selected=[];leaders=[];all_rows=[];history=[]
    for i in (1,2,3):
        keys=list(R.round_keys(i,leaders))
        rows=panel(pool,'dev','round-'+str(i),single,keys)
        ranking=sorted((summary(rows,k) for k in keys),key=criterion,reverse=True)
        all_rows.extend(ranking)
        leaders=[r['key'] for r in sorted(all_rows,key=criterion,reverse=True)]
        history.append(dict(round=i,candidates=len(keys),ranking=ranking))
        # One candidate per round. All gates are fixed before running this sweep.
        valid=[r for r in ranking if min(r['gain'],r['source_gain'])>0]
        if valid:selected.append(dict(round=i,mode=single,dev=valid[0]))
    chosen=[r['dev']['key'] for r in selected]
    ab=panel(pool,'dev','avg-on-leaders','avg',chosen)
    sa=panel(pool,'dev','anchor-'+single,single,[])
    voted=sorted((summary(ab,k,sa) for k in [R.BASE,*chosen]),key=criterion,reverse=True)
    if criterion(voted[0])[0]>0:selected.append(dict(round=4,mode='avg',dev=voted[0]))
    state('正在开发集上比较波动、局部差异和变化速度三类网络输入。')
    neural=neural_panel('dev',single)
    ranked=sorted((summary(neural,k) for k in neural[0]['scores'] if k!=R.BASE),key=criterion,reverse=True)
    if criterion(ranked[0])[0]>0:selected.append(dict(round=5,mode='neural',dev=ranked[0]))
    policy=dict(anchor=single,anchors=anchors,history=history,voted=voted,neural=ranked,selected=selected,rule_sha=RULESHA,
                champion=max(selected,key=lambda x:criterion(x['dev']))['round'] if selected else None)
    emit(D/'locked.json',policy)
    return policy
def apply(pool,policy):
    single=policy['anchor'];sel=policy['selected']
    ref=panel(pool,'eva','reference',single,[])
    published=[]
    for mode in (single,'avg'):
        items=[r for r in sel if r['mode']==mode]
        if not items:continue
        keys=[r['dev']['key'] for r in items if r['dev']['key']!=R.BASE]
        samples=panel(pool,'eva','locked-'+mode,mode,keys)
        for item in items:
            trial=summary(samples,item['dev']['key'],ref)
            if trial['gain']>0:
                published.append(dict(**item,eva=trial,method=R.describe(trial['key'])))
    for item in sel:
        if item['mode']!='neural':continue
        key=item['dev']['key']
        trial=summary(neural_panel('eva',single,key),key,ref)
        if trial['gain']>0:published.append(dict(**item,eva=trial,method=NV.describe(key)))
    return published
def run():
    data_check()
    while True:
        dest=[taskdir('mr',step)/'summary.json' for step in range(16000,25000,1000)]
        n=sum(p.exists() for p in dest)
        if n==9:break
        state(f'已完整评测 {n}/9 份多分辨率权重。等待完整成绩，再核对 49% 目标。')
        time.sleep(180)
    scores=[read(p)['metrics']['VUS-PR'] for p in dest]
    best=max(scores)
    if best>.49:
        state(f'原始协议的最高 VUS-PR 已达 {best*100:.4f}%，无需追加探索。',True);return
    state('基线未超过 49%。正在独立开发集上生成三份固定权重的多尺度输入。')
    from a100 import portable
    import torch
    work=portable()
    torch.cuda.set_per_process_memory_fraction(.11)
    for s in STEPS:
        while not work.process('mr',s,'dev'):time.sleep(15)
    work.live=[None,None]
    import gc;gc.collect();torch.cuda.empty_cache()
    from multiprocessing import get_context
    with ProcessPoolExecutor(6,mp_context=get_context('spawn')) as ex:
        state('正在开发集上选择统一权重并迭代输入、统计与打分规则。')
        lock=D/'locked.json'
        policy=read(lock) if lock.exists() else choose(ex)
        assert policy['rule_sha']==RULESHA
        state('开发集已锁定候选。正在对正式 180 条序列统一复核。')
        results=apply(ex,policy) if policy['selected'] else []
    winner=next((item for item in results if item['round']==policy['champion']),None)
    hit=winner is not None and winner['eva']['score']>.49
    emit(D/'public.json',dict(step=int(policy['anchor'])*1000,results=results,champion=policy['champion'],
          best_base=best,hit=hit,counts=[r['candidates'] for r in policy['history']],locked_sha=sha(D/'locked.json'),
          rule_sha=RULESHA))
    message='开发集首选方案在正式集超过 49%。' if hit else '已完成本轮冻结探索，开发集首选方案未证实超过 49%。不再根据正式分数回调参数。'
    state(message,True)
import hashlib
RULESHA=hashlib.sha256(''.join(sha(HERE/x) for x in ['exploration_rules.py','neural_views.py','explore.py']).encode()).hexdigest()
if os.environ.get('TRACE_AUX'):
    from shifted_attention.evaluation.tsad import backend
    period,_=backend(base.DATA,False)
    from TSB_AD.evaluation.basic_metrics import basic_metricor
if __name__=='__main__':
    assert os.environ.get('TRACE_AUX')
    run()
