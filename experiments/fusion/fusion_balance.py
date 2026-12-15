"""Label-free robust outer scale estimators and relative weight of levels and increments."""
from base import *
from fusion_ops import sp,pool
from exploration_rules import _rank
EST={'mean':'六尺度均值','prob':'平均概率','trim':'双侧截尾','median':'中位数','winsor':'双侧缩尾','hinge':'第二与第五项均值','tri':'三均值','hl':'成对均值的中位数','adjmid':'相邻均值的中位数','logtrim':'对数域截尾','ptrim':'概率域截尾','trimrank':'秩域截尾'}
WEIGHTS={'equal':'等权','level':'原路双份','diff':'差分双份','eff':'有效支持长度','contrast':'分布偏离','diverse':'两路排序分辨率'}
BLEND={k+str(p):v+' · L'+str(p)for k,v in WEIGHTS.items()for p in (1,2,4,8)}
D=HERE/'fusion51'
def estimators(z):
    u=sp(z);v=np.sort(u,axis=0)
    m=(v[2]+v[3])*.5;q=(v[1]+v[4])*.5
    r=np.sort(np.stack([_rank(a)for a in u]),axis=0)
    return {**pool(z,['mean','prob','trim','median']),'winsor':(v[1]*2+v[2]+v[3]+v[4]*2)/6,'hinge':q,'tri':(m+q)/2,
            'hl':np.median(np.stack([(u[i]+u[j])/2 for i in range(6) for j in range(i,6)]),axis=0),
            'adjmid':np.median((u[:-1]+u[1:])*.5,axis=0),'logtrim':np.expm1(np.log1p(v[1:-1]).mean(0)),
            'ptrim':-np.expm1(-v[1:-1]).mean(0),'trimrank':r[1:-1].mean(0)}
def support(a):
    x=a/(a.max() or 1.)
    return float(x.mean()**2/max((x*x).mean(),1e-300))
def blends(a,b):
    x,y=_rank(a),_rank(b)
    u,v=support(a),support(b)
    def fraction(l,r):return float(l/(l+r))if l+r>1.e-15 else .5
    weights=dict(equal=.5,level=2/3,diff=1/3,eff=fraction(u,v),contrast=fraction(max(0.,1-u),max(0.,1-v)),diverse=fraction(x.std(),y.std()))
    q={}
    for p in (1,2,4,8):
        l,r=x**p,y**p
        for key,w in weights.items():
            val=w*l+(1-w)*r
            for t in range(p.bit_length()-1):val=np.sqrt(val)
            q[key+str(p)]=val
    return q
def one(job):
    from fusion_eval import grade,health,masks,existing,output
    from vusgrid import grade_many
    split,row,sign=job
    dst=D/'balance-scores'/split/(Path(row['file']).stem+'.json')
    if dst.exists():
        assert read(dst)['sign']==sign
        return
    z,b,h=existing(split,row)
    y,w=grade.observed(row);y=y.astype(bool);regions=masks(y)
    fn=row['file']
    tie=np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(fn.encode()).digest()[:8],'big'))).permutation(len(y))
    data={};diag={}
    ref=read(output('pair',split,row))
    for k,v in estimators(z).items():
        collection=blends(v,h)
        assert set(collection)==set(BLEND)
        data[k]=grade_many(y,collection,w)
        if k in ('mean','trim','prob','median'):
            for j,vv in [('equal1','mean'),('equal2','rms'),('equal4','l4')]:
                assert abs(data[k][j]-ref['data']['pair'][k][vv])<1.e-9
        diag[k]={j:health(a,y,regions,tie)for j,a in collection.items()}
    counts=[int(regions[0].sum()),int(regions[1].sum()),len(regions[2])]
    emit(dst,dict(file=fn,source=ref['source'],sign=sign,counts=counts,data={'balance':data},diag={'balance':diag}))
    print(split,fn[:3],flush=True)
def main():
    from concurrent.futures import ProcessPoolExecutor
    from fusion_eval import stamp
    from explore import data_check
    import datetime
    data_check()
    info=dict(parent=stamp(),weights=WEIGHTS,estimators=EST,blend=BLEND,sha={'fusion_balance.py':sha('fusion_balance.py')})
    sig=hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()
    p=D/'balance.json'
    if p.exists():assert read(p)['sign']==sig
    else:emit(p,dict(**info,sign=sig,time=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    with ProcessPoolExecutor(12) as ex:
        for sp in ('dev','eva'):
            list(ex.map(one,[(sp,r,sig)for r in sorted(read(sp+'.json'),key=lambda x:-x['n'])]))
    print('balance complete')
if __name__=='__main__':main()
