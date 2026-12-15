from study50 import *
import torch
from detector import Reader
from shifted_attention.evaluation.softplus import SixScaleSoftplus
import advanced50
def run():
    torch.cuda.set_per_process_memory_fraction(.15)
    out=[]
    rows=[r for r in read('eva.json') if int(r['file'].split('_')[0]) in (16,17,15,166,20,51)]
    assert len(rows)==6
    vals=read(D/'ablate.json')['rows']
    test=read(D/'verified-independent.json')['methods']
    ref=next(x['eva']['pairs'] for x in test if x['dev']['key']=='a50_innovation')
    for m,s in [('mr',22000),('trace',16000)]:
        model=Reader(a100.path(m,s),m)
        assert model.sha==read(a100.path(m,s).with_suffix('.json'))['weights']
        single=SixScaleSoftplus(model.net,grid='native')
        for r in rows:
            x=observations(r)
            fn=r['file']
            with np.load(taskdir(m,s)/'scores'/(name(r)+'.npz')) as a:
                last=np.logaddexp(0.,a['z1'])
            score=single.decision_function(x)
            err=float(np.max(abs(last-score)))
            assert err<1e-6,(fn,err)
            v=vals[fn]['values'][m+str(s)]['raw']
            y,w=grade.observed(r)
            direct=float(volume(basic_metricor(),y,score,w)[-1])
            assert abs(direct-v)<1e-9,(direct,v)
            row=dict(model=m,step=s,file=fn,max_err=err,vus_diff=direct-v)
            if m=='mr' and int(fn[:3]) in [16,15,166]:
                z,b=raw('eva',r)
                aug=dict(advanced50.scores(x,z,['a50_innovation']))['a50_innovation']
                actual=float(basic_metricor().RangeAUC_volume_opt(y,aug,w)[-1])
                expected=next(q for f,q,_ in ref if f==fn)
                assert abs(actual-expected)<1e-9,(actual,expected)
                row['official_diff']=actual-expected
            out.append(row);print(row)
        model.clear();del model,single
    emit(D/'parity50.json',out)
if __name__=='__main__':run()
