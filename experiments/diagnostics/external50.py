"""Descriptive only, no search on this panel. Perturb the six grid inputs one by one."""
from study50 import *
from detector import channels
def diagnostics(y,s,g,w):
    v=volume(g,y,s,w)[-1]
    normal=s[y==0];n=len(normal)
    a=np.sort(normal)
    top=np.partition(normal, n-int(n*.01))[n-int(n*.01)] if n>=100 else float('inf')
    mid=np.zeros(len(y),bool)
    for l,h in g.range_convers_new(y):
        end=h+1; cut=(end-l)//4;mid[l+cut:end-cut]=True
    edge=(y==1)&~mid
    def rate(t):return float((s[t]>top).mean()) if t.sum() else None
    return dict(vus=v,normal99=float(top),mid_med=float(np.median(s[mid])),mid_1=rate(mid),edge_1=rate(edge),hit=float(np.mean(s[y==1]>top)),rank=float(np.mean(a.searchsorted(s[mid])/n)))
def calc(r):
    y,w=grade.observed(r)
    result={}
    for m,step in (('mr',22000),('trace',16000)):
        with np.load(taskdir(m,step)/'scores'/(name(r)+'.npz')) as a:
            assert str(a['source'])==r['source_sha'] and str(a['checkpoint'])==read('weights/'+m+str(step)+'.json')['checkpoint']
            s=[np.logaddexp(0.,d) for d in channels(len(y),a)]
            assert np.array_equal(sum(s)/6.,a['score'])
        g=basic_metricor()
        vals={'all':diagnostics(y,sum(s)/6.,g,w)}
        assert abs(vals['all']['vus']-read(taskdir(m,step)/'rows'/(name(r)+'.json'))['metrics']['VUS-PR'])<1e-9
        for i,scale in enumerate(R.SCALES):
            vals[str(scale)]=diagnostics(y,s[i],g,w)
            vals['drop'+str(scale)]=volume(g,y,sum(s[:i]+s[i+1:])/5,w)[-1]
        result[m]=vals
    return r['file'],result
if __name__=='__main__':
    rows=[r for r in read('eva.json') if '_Exathlon_' in r['file']]
    assert len(rows)==25
    with ProcessPoolExecutor(18) as pool:
        out=dict(parallel(pool,calc,rows))
    emit(D/'external50.json',out)
