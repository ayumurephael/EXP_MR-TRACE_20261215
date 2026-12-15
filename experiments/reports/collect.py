"""Local benchmark summaries and exact checkpoint candidates."""
from base import *
def candidates(suite,m):
    out=[]
    for k,s in order():
        p=HERE/suite/k/str(s)/'summary.json'
        if k==m and p.exists():
            r=read(p)
            keys='metrics' if suite=='tsb' else 'dataset_equal'
            v=r[keys] if suite=='tsb' else r[keys]['metrics']
            assert np.isfinite(v['VUS-PR'])
            out.append((v['VUS-PR'],-s,r))
    return sorted(out,reverse=True)
def targets():
    out={}
    for suite in ('tsb','timercd'):
        out[suite]={}
        for m in ARCH:
            rows=candidates(suite,m)
            if not rows:continue
            d=rows[0][-1]
            items={k['file']:k for k in d['series']}
            files={}
            for name,v in d['files'].items():
                path=HERE/suite/m/str(d['step'])/'viewer'/(Path(name).stem+'.npy')
                r=items[name]
                rec=dict(v,path=path.relative_to(HERE).as_posix(),score_array_sha256=r.get('score_sha256') if suite=='tsb' else None)
                if not rec['score_array_sha256']:del rec['score_array_sha256']
                if suite=='tsb':rec.update(source_sha256=r['source_sha'],n=r['n'])
                files[name]=rec
            out[suite][m]=dict(step=d['step'],provisional=len(rows)!=9,files=files,checkpoint_sha256=d['checkpoint_sha256'])
    return out
def count_best():
    return sum((HERE/v['path']).exists() for models in targets().values() for d in models.values() for v in d['files'].values())
