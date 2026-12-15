"""Development-first frozen MR 22000. Independent official receipts; never read Eva for search."""
import os,sys,time,datetime,hashlib,json,operator,traceback
from base import *
import a100,grade
from concurrent.futures import ProcessPoolExecutor,as_completed
from TSB_AD.evaluation.basic_metrics import basic_metricor
from metric_tiles import volume
from explore import data_check,cached,criterion,summary
import exploration_rules as R
D=HERE/'analysis50'
STEP=22000
PREFIX='mr22000'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
def state(msg,done=False,**kw):
    print(now(),msg,flush=True)
    emit('explore/status.json',dict(message=msg,at=now(),done=done,target=.50,**kw))
def ckcheck():
    p=HERE/'weights'/f'{PREFIX}.pt'
    meta=read(p.with_suffix('.json'))
    assert sha(p)==meta['weights'] and meta['step']==STEP and meta['model']=='mr'
    return meta
def raw(split,r):
    z=cached(split,r,STEP)
    return z,sum(np.logaddexp(0.,v) for v in z)/6.
def name(r):return Path(r['file']).stem
def candidate(folder,r,key):
    return D/folder/key/(name(r)+'.npy')
def evaluate(r,split,src):
    y,w=grade.observed(r)
    g=basic_metricor()
    vs={}
    for k,s in src.items():
        assert s.shape==y.shape and np.isfinite(s).all(),(k,r['file'])
        vs[k]=float(volume(g,y,s,w)[-1])
        assert 0<=vs[k]<=1.000001
    if split=='eva':
        assert abs(vs['base']-read(taskdir('mr',STEP)/'rows'/(name(r)+'.json'))['metrics']['VUS-PR'])<1e-9
    return dict(source=read('disjoint.json')[r['file']][2],file=r['file'],scores=vs)
def rank(rows,keys):
    return sorted([summary(rows,k) for k in keys],key=criterion,reverse=True)
def select(ranking):
    return next((v for v in ranking if min(v['gain'],v['source_gain'])>0),None)
def parallel(pool,fn,jobs):
    futures={pool.submit(fn,j):i for i,j in enumerate(jobs)}
    a=[None]*len(jobs)
    for idx,ft in enumerate(as_completed(futures)):
        a[futures[ft]]=ft.result()
        if (idx+1)%15==0 or idx+1==len(a):print(fn.__name__,idx+1,len(a))
    return a
def cpu_rules(family,x,z,keys):
    if family=='advanced':
        import advanced50 as A
        return dict(A.scores(x,z,keys))
    if family=='texture':
        import texture50 as T
        return dict(T.scores(x,z,keys))
    assert family=='classic'
    return dict(R.scores(x,z,keys))
def cpu_dev(j):
    stage,family,keys,r=j
    p=D/'dev'/stage/(name(r)+'.json')
    token=hashlib.sha256(json.dumps([family,keys,r,sha(HERE/({'classic':'exploration_rules','advanced':'advanced50','texture':'texture50'}[family]+'.py'))]).encode()).hexdigest()
    if p.exists() and read(p).get('token')==token:return read(p)
    x=observations(r)
    z,b=raw('dev',r)
    d=cpu_rules(family,x,z,keys)
    assert set(d)==set(keys)
    for k,s in d.items():emit(candidate('features',r,k),s)
    out=evaluate(r,'dev',dict(base=b,**d))
    out['token']=token;emit(p,out);return out
def stage(pool,tag,family,keys):
    print(now(),tag,keys)
    dev=read('dev.json')
    rows=parallel(pool,cpu_dev,[(tag,family,keys,r) for r in dev])
    ranking=rank(rows,keys)
    print(tag,[(r['key'],r['score'],r['gain'],r['source_gain']) for r in ranking[:4]])
    ret=dict(tag=tag,family=family,ranking=ranking,selected=select(ranking))
    emit(D/'rounds'/(tag+'.json'),ret)
    return ranking
def main(step):
    data_check();ckcheck()
    while not (taskdir('mr',STEP,'dev')/'inferred.json').exists():
        time.sleep(10)
    with ProcessPoolExecutor(12) as ex:
        if step=='classic':
            winners=[]
            for i in range(1,4):
                keys=list(R.round_keys(i,[d['key'] for d in sorted(winners,key=criterion,reverse=True)]))
                winners.extend(stage(ex,'classic'+str(i),'classic',keys))
        else:
            import importlib
            a=importlib.import_module(step+'50')
            stage(ex,step,step,list(a.KEYS))
if __name__=='__main__':main(sys.argv[1])
