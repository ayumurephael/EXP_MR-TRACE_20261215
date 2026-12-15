"""Audit frozen-grid receipts. Development selection has no access to any Eva scores."""
from base import *
from itertools import product
import datetime
from fusion_balance import BLEND,EST
D=HERE/'fusion51'
PR=read(D/'plan.json')
EXT=read(D/'added.json')
I=PR['inner'];O=PR['outer'];K=EXT['names'];P=EXT['pairs']
V={'outer':'只变外层','pair':'外层 × 两路','raw':'内层 × 外层','extra':'粗分支校准','twin':'两路内外层','joint':'两路独立外层 × 两路合并','order':'先合两路或最后取 L4','balance':'稳健外层 × 两路比重','cross':'内部读出 × 稳健外层'}
GR={'cross':('cross',),'outer':('raw','mix'),'pair':('pair',),'raw':('raw','mix'),'extra':('cal','calmix'),'twin':('delta','both'),'joint':('joint',),'balance':('balance',),'order':('mix4','delta4','both4','early','earlymax')}
M={**PR['modes'],'cross':'内部读出 × 稳健外层','balance':'稳健外层 × 比重','mix4':'原序列改融合 · L4','delta4':'差分改融合 · L4','both4':'两路同改 · L4','early':'内均值 · 同倍率先合两路','earlymax':'内最大 · 同倍率先合两路','pair':'原路外融合 × 双路合并','cal':'校准 · 原序列','calmix':'校准 · 原序列和差分','joint':'独立外融合 × 双路合并'}
def columns(stage):
    return {'outer':(['mean'],O),'pair':(O,P),'raw':(I,O),'extra':(K,['mean','trim','rms']),'twin':(I,O),'joint':([a+'/'+b for a in O for b in O],P)}[stage]
def specs(stage):
    if stage=='cross':return list(product(('cross',),I,[x+'/'+y for x in EST for y in ('level8','contrast4','level4','equal8')]))
    if stage=='balance':return list(product(('balance',),EST,BLEND))
    if stage=='order':
        return list(product(GR[stage][:3],I,O))+list(product(GR[stage][3:],P,['mean','trim','rms','median','max','geom']))
    return list(product(GR[stage],*columns(stage)))
def description(key):
    mode,i,j=key
    if mode=='cross':
        a,b=j.split('/')
        return '原路 '+I[i]+' / '+EST[a]+' · '+BLEND[b]
    if mode=='balance':return EST[i]+' / 差分均值 · '+BLEND[j]
    if mode.startswith('early'):return M[mode]+' · '+P[i]+' / '+O[j]
    if mode=='pair':return '内均值 · 原 '+O[i]+' / 差分均值 · '+P[j]
    if mode=='joint':
        a,b=i.split('/')
        return '内均值 · 原 '+O[a]+' / 差分 '+O[b]+' · '+P[j]
    if mode.startswith('cal'):return M[mode]+' · '+K[i]+' / '+O[j]
    return M[mode]+' · '+I[i]+' / '+O[j]
def load(stage,sp,names):
    p=(D/'balance-scores'/sp if stage=='balance' else D/'scores'/stage/sp)
    file=D/('added.json' if stage in ('extra','pair') else stage+'.json' if stage in ('order','joint','balance','cross') else 'plan.json')
    if not file.exists():return {}
    sig=read(file)['sign']
    out={}
    for fn in names:
        path=p/(Path(fn).stem+'.json')
        if not path.exists():continue
        r=read(path)
        assert r['sign']==sig and r['file']==fn and r['source']==names[fn],fn
        out[fn]=r
    return out
def val(row,k):
    m,i,j=k
    return row['data'][m][i][j]
def array(rows,keys):
    a=np.array([[val(r,k) for k in keys] for r in rows.values()],dtype=float)
    assert np.isfinite(a).all() and a.min()>=0 and a.max()<=1.000001
    return a
def select(gain,groups):
    # Duplicating files from one source cannot inflate both ranking criteria.
    macro=np.mean([gain[groups==s].mean(0) for s in np.unique(groups)],axis=0)
    filemean=gain.mean(0)
    worst=np.min([gain[groups!=s].mean(0) for s in np.unique(groups)],axis=0)
    return np.minimum(filemean,macro),worst,filemean,macro
def keys_for(sp):
    m=read(HERE/'disjoint.json')
    return {f:m[f][2] for f in sorted(x['file'] for x in read(HERE/(sp+'.json')))}
def choose():
    names=keys_for('dev')
    assert len(names)==12
    groups=np.array(list(names.values()))
    chosen={};gains={};refs={}
    for stage in V:
        rows=load(stage,'dev',names)
        if len(rows)!=len(names):continue
        keys=specs(stage);a=array(rows,keys)
        if stage=='outer':
            for m in ('raw','mix'):refs[m]=a[:,keys.index((m,'mean','mean'))]
        for mode in GR[stage]:
            key=stage+'-'+mode
            base=refs['raw' if mode in ('cal','raw') else 'mix']
            ids=[j for j,k in enumerate(keys) if k[0]==mode]
            x=a[:,ids];diff=x-base[:,None]
            criteria=select(diff,groups)
            idx=max(range(len(ids)),key=lambda j:tuple(float(v[j]) for v in criteria))
            chosen[key]=dict(stage=stage,key=keys[ids[idx]],dev=float(x[:,idx].mean()),objective=float(criteria[0][idx]),worst_removed=float(criteria[1][idx]),gain=float(criteria[2][idx]),macro=float(criteria[3][idx]))
            gains[key]=(keys,ids,criteria,x)
    # Also allow keeping previous RMS; prefer stability on the development sources.
    ranked=[]
    for key,(keys,ids,c,x) in gains.items():
        score=select(x-refs['mix'][:,None],groups)
        idx=max(range(len(ids)),key=lambda j:tuple(float(z[j]) for z in score))
        ranked.append((tuple(float(z[idx]) for z in score),key,keys[ids[idx]]))
    if not ranked:return {},None
    entry=max(ranked)
    selection=dict(key=entry[2],stage=entry[1].split('-')[0],criteria=entry[0])
    response=dict(by_group=chosen,all=selection,files=list(names),splits_sha=sha(HERE/'disjoint.json'))
    emit(D/'dev-selection.json',response)
    return chosen,selection
def summary():
    dev,selection=choose()
    names=keys_for('eva')
    files=list(names)
    sources=np.array(list(names.values()))
    assert len(files)==180
    ex=sources=='Exathlon';assert ex.sum()==25
    ident={r['file']:(r['matrix'],r['label']) for r in read(HERE/'persistence.json')['records']}
    keep=np.sort(np.unique(np.array([str(ident[f]) for f in files]),return_index=True)[1])
    assert len(keep)==164
    out={'inner':I,'outer':O,'modes':PR['modes'],'blocks':{},'sizes':{},'progress':read(D/'live.json'),'results':{},'best':{},'dev':dev,'selection':selection,'total':sum(len(specs(k)) for k in V),'finished':0}
    refs={};vals={};cases={}
    for stage in V:
        rows=load(stage,'eva',names);sz=len(rows);out['sizes'][stage]=sz
        if stage=='balance':out['progress']['sizes'][stage]={'dev':len(load(stage,'dev',keys_for('dev'))),'eva':sz}
        if stage=='extra' and sz:
            records=[s for r in rows.values() for s in r['stats'].values()]
            mass=np.sum([r['mass']for r in records],axis=0);n=sum(r['n'] for r in records)
            out['branches']=dict(n=n,mass=mass.tolist(),share=(mass/mass.sum()).tolist(),means=(np.sum([r['sums']for r in records],0)/n).tolist(),above=sum(r['above'] for r in records),winners=np.sum([r['win']for r in records],0).tolist())
        if stage in ('raw','twin'):
            for m in GR[stage]:out['blocks'][m]=dict(n=sz)
            if stage=='raw':
                out['per_source']={}
                for label in sorted(set(sources)):
                    cohort=[f for f in names if names[f]==label]
                    ready=[rows[f] for f in cohort if f in rows]
                    a=dict(n=len(ready),total=len(cohort))
                    if len(ready)==len(cohort):
                        vs=array({r['file']:r for r in ready},[('raw',v,'mean')for v in ['mean','max','fine','mid','slow']]+[('raw','mean','max'),('raw','max','max')])
                        a.update(scores=vs.mean(0).tolist(),plus=int((vs[:,1]-vs[:,0]>1e-10).sum()),minus=int((vs[:,1]-vs[:,0]<-1.e-10).sum()))
                    out['per_source'][label]=a
                out['contrast']=[dict(file=f,mean=val(r,('raw','mean','mean')),mx=val(r,('raw','max','mean')),fine=val(r,('raw','fine','mean')),mm=val(r,('raw','max','max')),short=val(r,('raw','mid','mean')),slow=val(r,('raw','slow','mean'))) for f,r in rows.items() if f[:3] in ('016','020','051','115','163','166','172','182','193','199')]
            if sz:out['maxerr_'+stage]=max(r['error'] for r in rows.values())
        if sz!=len(names):continue
        keys=specs(stage);x=array(rows,keys)
        out['finished']+=len(keys)
        if stage=='outer':
            for m in ('raw','mix'):refs[m]=x[:,keys.index((m,'mean','mean'))]
            assert np.max(np.abs(np.array([refs['raw'].mean(),refs['mix'].mean()])-[.4739421694,.4910044857961664]))<1.e-8
        if stage!='joint':
            counts=np.sum([r['counts']for r in rows.values()],axis=0)
            assert counts.tolist()==[133717,432109,287]
        block={}
        verified=read(D/'joint-verified.json')if stage=='joint' and (D/'joint-verified.json').exists() else {}
        for ix,k in enumerate(keys):
            m,i,j=k;v=x[:,ix]
            ref=refs['raw' if m in ('raw','cal') else 'mix']
            delta=v-ref
            if k in vals:assert np.max(abs(v-vals[k]))<1.e-8
            if stage=='pair' and j=='rms':assert np.max(abs(v-vals['mix','mean',i]))<1.e-8
            if stage=='joint' and i.endswith('/mean'):assert np.max(abs(v-vals['pair',i.split('/')[0],j]))<1.e-8
            if stage=='order' and m=='mix4' and i=='mean':assert np.max(abs(v-vals['pair',j,'l4']))<1.e-8
            if stage=='cross' and i=='mean':
                op,method=j.split('/')
                assert np.max(abs(v-vals['balance',op,method]))<1e-8
            vals[k]=v
            diag=None
            if stage!='joint':
                d=np.sum([r['diag'][m][i][j] for r in rows.values()],0)
                diag=[float(q) for q in d/[counts[0],counts[1],1,counts[0],counts[1],1]]
            if verified.get("ok") and '/'.join(k)==verified['key']:
                assert abs(float(v.mean())-verified['mean'])<1.e-8
                diag=verified['diag']
            block['|'.join(k)]=dict(key=k,mean=float(v.mean()),gain=float(delta.mean()),ex=float(v[ex].mean()),rest=float(v[~ex].mean()),unique=float(v[keep].mean()),win=int((delta>1e-10).sum()),loss=int((delta< -1.e-10).sum()),diag=diag)
        for m in GR[stage]:
            out['best'][stage+'-'+m]=max((r for r in block.values() if r['key'][0]==m),key=lambda r:r['mean'])
            if stage in ('raw','twin'):
                out['blocks'][m]['grid']={i:{j:block['|'.join((m,i,j))]['mean']for j in O}for i in I}
        out['results'].update(block)
    win=max(out['results'].values(),key=lambda v:v['mean'])
    out['winner']=win
    ck=selection and selection['key']
    out['chosen_eval']=out['results'].get('|'.join(ck)) if ck else None
    v=vals[tuple(win['key'])]
    comparisons={}
    for source in sorted(set(sources)):
        mask=sources==source
        comparisons[source]=[int(mask.sum())]+[float(z[mask].mean())for z in (refs['raw'],refs['mix'],v)]+[float((v[mask]-refs['mix'][mask]).sum()/180)]
    out['by_source']=comparisons
    out['by_file']=[(fn,src,float(a),float(b),float(c))for fn,src,a,b,c in zip(files,sources,refs['raw'],refs['mix'],v)]
    out['done']=bool(out['progress']['done']) and all(n==180 for n in out['sizes'].values()) and len(dev)==sum(map(len,GR.values()))
    out['stamp']=datetime.datetime.fromtimestamp(out['progress']['time'],datetime.timezone.utc).astimezone().isoformat(timespec='seconds')
    emit(D/'status.json',out)
    return out
if __name__=='__main__':
    x=summary();print(x['winner'],x['selection'],x['chosen_eval'],x['sizes'],x.get('branches'))
