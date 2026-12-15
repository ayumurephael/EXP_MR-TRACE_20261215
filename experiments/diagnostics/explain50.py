"""Exact contributions to the separation of positives and the hardest one percent of normals.
This is a diagnostic of the existing aggregate only. It is not used for selecting rules."""
from study50 import *
from detector import channels
def run(r):
    y,w=grade.observed(r)
    labels=y.astype(bool)
    g=basic_metricor()
    mid=np.zeros(len(y),bool)
    for l,h in g.range_convers_new(y):
        idx=np.arange(l,h+1)
        mid[idx[(3*(idx-l)//len(idx))==1]]=True
    results={}
    for model,t in [('trace',16000),('mr',22000)]:
        with np.load(taskdir(model,t)/'scores'/(name(r)+'.npz')) as a:
            assert str(a['source'])==r['source_sha'] and str(a['checkpoint'])==read('weights/'+model+str(t)+'.json')['checkpoint']
            s=np.stack([np.logaddexp(0.,q) for q in channels(len(y),a)])
            b=a['score']
        assert np.array_equal(sum(s)/6.,b)
        normal=np.where(~labels)[0]
        top=normal[np.argsort(-b[normal],kind='stable')[:max(1,len(normal)//100)]]
        diff=(s[:,mid].mean(1)-s[:,top].mean(1))/6
        assert abs(diff.sum()-(b[mid].mean()-b[top].mean()))<1e-9
        details=[]
        for l,h in g.range_convers_new(y):
            mask=mid&(np.arange(len(y))>=l)&(np.arange(len(y))<=h)
            v=(s[:,mask].mean(1)-s[:,top].mean(1))/6
            details.append(v.tolist())
        results[model]=dict(pos=s[:,mid].mean(1).tolist(),hard=s[:,top].mean(1).tolist(),mean=diff.tolist(),events=details)
    return r['file'],results
if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:
        emit(D/'ext-detail.json',dict(pool.map(run,[r for r in read('eva.json') if '_Exathlon_' in r['file']])))
