"""Offline, frozen-checkpoint TRACE score alternatives. No labels, source names or prefix.
All arrays are native time order. A candidate is a global rule over the entire split.
Call scores(x, logits, round_keys(1)) or scores(x, logits, [BASE, *specific_keys]).
Round 2/3 leaders are PRIOR development rankings, never evaluation outcomes.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np

BASE='base'
SCALES=(1,2,4,8,16,32)
# Each letter selects a pooling statistic from _raw(). The full series, not a
# presumed healthy prefix, supplies a single unsupervised empirical distribution.
_GROUPS={
    'state_max':('lm',), 'state_rms':('lr',),
    'change_max':('dm',), 'change_rms':('dr',),
    'pulse_max':('pm',), 'pulse_rms':('pr',),
    'jitter_max':('jm',), 'jitter_rms':('jr',),
    'common':('lc',), 'spread':('ls',),
    'all_sparse':('lm','dm','pm','jm'), 'all_dense':('lr','dr','pr','jr'),
    'level_motion':('lm','lr','dm','dr'), 'level_texture':('lm','lr','jm','jr'),
    'synchrony':('lc','ls'), 'all_raw':('lm','lr','dm','dr','pm','pr','jm','jr','lc','ls'),
}
_ROUND1=('mean_logit','median','rms','peak','rank_mean','rank_tail','fine','coarse',
         'adjacent','median_normalized','context','context_rank',
         'state_max','state_rms','change_max','change_rms','pulse_max','pulse_rms',
         'jitter_max','jitter_rms','common','spread','all_sparse','all_dense')
_ROUND2=('probability','adjacent_rank','level_motion','level_texture','synchrony','all_raw')
_ROUND3=('context_or','context_both','model_raw_or','model_raw_both')
ROUNDS={1:_ROUND1,2:_ROUND2,3:_ROUND3}
_STATIC=(BASE,*_ROUND1,*_ROUND2,*_ROUND3)
_MODEL=frozenset(_STATIC)-set(_GROUPS)-{'model_raw_or','model_raw_both'}
_RAW=frozenset(_GROUPS)|{'model_raw_or','model_raw_both'}
_OPERATORS=('mean','both','rms','tail','peak','harmonic')


def _parse(key):
    if key in _STATIC:return None
    if not isinstance(key,str) or key[:3] not in ('r2_','r3_'):
        raise ValueError('Unknown rule '+str(key))
    round_no=int(key[1])
    op, rest=key[3:].split('_',1)
    parts=rest.split('__' if round_no==2 else '--')
    if op not in _OPERATORS or len(parts)!=2:raise ValueError('Malformed fusion '+key)
    for item in parts:
        if item in _STATIC:continue
        if round_no!=3 or not item.startswith('r2_'):raise ValueError('Invalid parent '+item)
        _parse(item)
    return op,*parts


def round_keys(round_no, leaders=()):
    """Static methods plus deterministic combinations of earlier development leaders.
    Up to 6 dynamic variants each round. Order and ties are provided by the caller.
    A family-balanced pair and an anchor pair are used even if early ranks coincide.
    """
    base=ROUNDS[round_no]
    if round_no==1:return base
    parents=[]
    for name in leaders:
        if not isinstance(name,str):raise TypeError('Pass model names, in development order')
        _parse(name)
        if name.startswith(('r3_',f'r{round_no}_')) or name in ROUNDS[round_no]:continue
        if round_no==2 and name in ROUNDS[3]:continue
        if name not in parents:parents.append(name)
    if not parents:return base
    first=parents[0]
    second=next((p for p in parents if p!=first), BASE if first!=BASE else 'rank_mean')
    model=next((p for p in parents if p in _MODEL),BASE)
    stat=next((p for p in parents if p in _RAW),'state_rms')
    anchor=(first,BASE if first!=BASE else second)
    families=(model,stat)
    best=(first,second)
    # Unweighted rank blends keep independent scales comparable.
    ops=('mean','both','rms','tail','mean','both') if round_no==2 else (
         'harmonic','peak','mean','both','rms','tail')
    extra=[]
    for op,pair in zip(ops,(families,families,best,best,anchor,anchor)):
        a,b=sorted(pair)
        key=f'r{round_no}_{op}_{a}'+('__' if round_no==2 else '--')+b
        if key not in extra:extra.append(key)
    return (*base,*extra)


def _rank(a):
    """Mid-distribution function: ties share a value. Endpoints never equal 0/1."""
    n=len(a)
    order=np.argsort(a,kind='stable')
    values=a[order]
    edges=np.r_[0,np.flatnonzero(values[1:]!=values[:-1])+1,n]
    ranks=np.empty(n,dtype=np.float64)
    ranks[order]=np.repeat((edges[:-1]+edges[1:])/(2.*n),np.diff(edges))
    return ranks


def _fuse(op,a,b):
    if op=='mean':return (a+b)/2
    if op=='both':return np.sqrt(a*b)
    if op=='rms':return np.sqrt((a*a+b*b)/2)
    if op=='tail':return -.5*(np.log1p(-a)+np.log1p(-b))
    if op=='peak':return np.maximum(a,b)
    if op=='harmonic':return 2*a*b/(a+b)
    raise ValueError(op)


def _sizes(n):
    """Use dyadic grids with >=4 full blocks, plus native observations always."""
    d=1
    while d<=max(1,n//4):
        yield d
        d*=2


def _restore(v,n,d):
    if d==1:return v
    pos=np.arange(0,n,d)
    ctr=(pos+np.minimum(n,pos+d)-1)*.5
    return np.interp(np.arange(n),ctr,v)


def _temporal(v):
    # Nonoverlapping dyadic averages, weighted for actual sample counts at each tail.
    n=len(v);s=np.zeros(n);r=np.zeros(n)
    for count,d in enumerate(_sizes(n),start=1):
        p=np.arange(0,n,d)
        z=np.add.reduceat(v,p)/np.minimum(d,n-p)
        s+=_restore(z,n,d)
        r+=_restore(_rank(z),n,d)
    return s/count,r/count


def _signed(a):
    """Robust signed evidence per channel over time, in float64."""
    delta=a-np.median(a,axis=-1,keepdims=True)
    magnitude=np.abs(delta)
    scale=np.median(magnitude,axis=-1,keepdims=True)
    scale=np.where(scale>0,scale,magnitude.mean(axis=-1,keepdims=True))
    magnitude/=np.where(scale>0,scale,1.)
    np.log1p(magnitude,out=magnitude)
    return np.copysign(magnitude,delta)


def _metrics(block, feature):
    if feature in ('l','j'):return _signed(block)
    if feature=='d':
        if block.shape[1]==1:return np.zeros_like(block)
        signed=_signed(np.diff(block,axis=-1))
        return np.pad(signed,((0,0),(1,0)),mode='constant')
    if feature=='p':
        padded=np.pad(block,((0,0),(1,1)),mode='edge')
        return _signed(2*block-padded[:,:-2]-padded[:,2:])
    raise ValueError(feature)


def _raw(x, wanted):
    """Chunk the channel axis. Peak storage O(n*features + max(n, 524288)).
    No n x n, c x c, or n x c x levels x statistics allocations.
    """
    n,c=x.shape
    features=sorted({k[0] for k in wanted})
    out={key:np.zeros(n) for key in sorted(wanted)}
    for count,d in enumerate(_sizes(n),start=1):
        p=np.arange(0,n,d)
        length=np.minimum(d,n-p)
        # Coarse grids use block sums rather than recursive means so odd-length
        # tails have their exact support. Only one channel chunk is materialized.
        state={key:np.zeros(len(p)) for key in out}
        if 'ls' in out:state.setdefault('lc',np.zeros(len(p)))
        step=max(1,524288//n)
        for start in range(0,c,step):
            source=np.ascontiguousarray(x[:,start:start+step].T,dtype=np.float64)
            block=source if d==1 else np.add.reduceat(source,p,axis=-1)/length
            for f in features:
                if f=='j':
                    motion=np.abs(np.diff(source,axis=1,prepend=source[:,:1]))
                    q=motion if d==1 else np.add.reduceat(motion,p,axis=-1)/length
                else:q=block
                y=_metrics(q,f)
                if f+'m' in state:
                    np.maximum(state[f+'m'],np.max(np.abs(y),axis=0),out=state[f+'m'])
                if f+'r' in state or f+'s' in state:
                    sq=np.einsum('ij,ij->j',y,y)
                    for suffix in ('r','s'):
                        if f+suffix in state:state[f+suffix]+=sq
                if f+'c' in state:state[f+'c']+=y.sum(axis=0)
        for key in out:
            values=state[key]
            if key.endswith('c'):values=np.abs(values/c)
            elif key.endswith('s'):
                if c==1:values=np.zeros_like(values)
                else:values=np.sqrt(np.maximum(0.,values/c-(state[key[0]+'c']/c)**2))
            elif key.endswith('r'):values=np.sqrt(values/c)
            out[key]+=_restore(_rank(values),n,d)
    for key in out:out[key]/=count
    return out


def _required(keys):
    fields=set()
    for name in keys:
        parts=_parse(name)
        if parts:fields.update(_required(parts[1:]))
        elif name in _GROUPS:fields.update(_GROUPS[name])
        elif name.startswith('model_raw_'):fields.update(_GROUPS['all_raw'])
    return fields


def scores(x,logits,keys=None):
    """Yield (global rule name, finite float64 [n]) in requested order.
    logits are aligned at original timestamps in the order 1,2,4,8,16,32.
    """
    x=np.asarray(x)
    z=np.asarray(logits,dtype=np.float64)
    if x.ndim!=2 or min(x.shape)<1 or z.shape!=(6,len(x)):
        raise ValueError('Expected x [n,c], logits [6,n]')
    if not np.isfinite(z).all() or not np.isfinite(x).all():
        raise ValueError('Incomplete input; use retained rows before invoking rules')
    keys=_STATIC if keys is None else ((keys,) if isinstance(keys,str) else tuple(keys))
    needed=_required(keys)
    # Keep the exact addition order and ufunc of the production detector.
    base=sum(np.logaddexp(0.,v) for v in z)/6.
    @lru_cache(None)
    def sp():
        return np.logaddexp(0.,z)
    @lru_cache(None)
    def raw():
        return _raw(x,needed)
    @lru_cache(None)
    def temporal():
        return _temporal(base)
    @lru_cache(None)
    def ranked():
        return np.stack([_rank(v) for v in sp()])
    @lru_cache(10)
    def ranks(name):
        return _rank(calc(name))
    def calc(name):
        if name==BASE:return base
        parts=_parse(name)
        if parts:
            op,a,b=parts
            return _fuse(op,ranks(a),ranks(b))
        if name=='mean_logit':return np.logaddexp(0.,z.mean(axis=0))
        if name=='median':return np.median(sp(),axis=0)
        if name=='rms':return np.sqrt(np.einsum('ij,ij->j',sp(),sp())/6.)
        if name=='peak':return sp().max(axis=0)
        if name=='rank_mean':return ranked().mean(axis=0)
        if name=='rank_tail':return -np.log1p(-ranked()).mean(axis=0)
        if name in ('fine','coarse'):
            w=np.array(SCALES,dtype=np.float64)
            if name=='fine':w=1./w
            return np.einsum('ij,i->j',sp(),w)/w.sum()
        if name in ('adjacent','adjacent_rank'):
            a=sp() if name=='adjacent' else ranked()
            return sum(np.sqrt(a[i]*a[i+1]) for i in range(5))/5.
        if name=='median_normalized':
            m=np.median(sp(),axis=1,keepdims=True)
            m=np.where(m>0,m,sp().mean(axis=1,keepdims=True))
            return np.log1p(sp()/np.where(m>0,m,1.)).mean(axis=0)
        if name=='probability':return (-np.expm1(-sp())).mean(axis=0)
        if name=='context':return temporal()[0]
        if name=='context_rank':return temporal()[1]
        if name.startswith('context_'):
            return _fuse('peak' if name.endswith('_or') else 'both',ranks(BASE),ranks('context_rank'))
        if name in _GROUPS or name.startswith('model_raw_'):
            selected=_GROUPS.get(name,_GROUPS['all_raw'])
            aux=sum(raw()[k] for k in selected)/len(selected)
            op='mean' if name in _GROUPS else ('peak' if name.endswith('_or') else 'both')
            return _fuse(op,ranks(BASE),_rank(aux))
        raise ValueError(name)
    try:
        for name in keys:
            value=calc(name)
            if not np.isfinite(value).all():raise ArithmeticError(name)
            yield name,value
    finally:
        for func in (ranks,raw,temporal,ranked,sp):func.cache_clear()


_RULE={
    'base':'B(t) 为六个 s_d(t) 的算术平均。原分数非负且上不封顶，每个尺度等权，细尺度可呈现瞬时尖峰，粗尺度可追踪长时间偏移。',
    'mean_logit':'先计算六条对齐 logit 的算术平均，再做一次 softplus。不同分辨率的正负证据可互相抵消，削弱单个分辨率过高的警报。',
    'median':'把同一时间的六个 s_d 从小到大排列，取第 3、4 个的平均。多数视图必须同时有反应，单尺度孤立噪声较难抬高总分。',
    'rms':'返回 sqrt(mean_d(s_d²))。大响应在平方域贡献较高，允许少量与真实异常时长匹配的尺度主导。',
    'peak':'取 max_d s_d。任一尺度强响应都能保留，适合防止其他尺度稀释很短或极长的异常，代价是可能放大单尺度假警报。',
    'rank_mean':'各自沿全序列对 s_d 求 R，每点输出六条百分位的算术平均。避免量纲或校准偏高的尺度长期主导。',
    'rank_tail':'各尺度先在自身时间轴上求 R(s_d)，每点输出六个 −ln(1−R(s_d)) 的均值。等百分位先对齐，不同视图的稀有高分再被非线性放大。',
    'fine':'以 1/d 为权重求 s_d 加权平均，除以权重之和。每个原始点的分辨率越高、独立观测越多，权重越高，鼓励保留短期变化。',
    'coarse':'以 d 为权重求 s_d 加权平均，除以权重之和。一个粗格涵盖的原始时间越长，权重越高，强调慢性偏移及延迟传播。',
    'adjacent':'对相邻倍频的五对尺度分别取 sqrt(s_d × s_2d)，再对五个结果求算术平均。只要求相邻尺度支持同一异常区间，减少孤立的尺度特有噪声。',
    'adjacent_rank':'沿时间分别求 R(s_d)，对五对相邻分辨率取 sqrt(R(s_d) × R(s_2d))，再求五对均值。对齐量纲后强调相邻时间跨度的一致性。',
    'median_normalized':'各尺度先算全段 s_d 的中位数 m_d。中位数为零改用均值，均值仍为零取 1。返回六个 ln(1+s_d/m_d) 的平均。通过自身典型响应缩放，缓和极大值对其他视图的遮蔽。',
    'probability':'每个分辨率计算 1−exp(−s_d)，随后取算术均值。此项代数上等于对六个 sigmoid(logit) 平均，用有界响应限制极少数过高分值。',
    'context':'以 B 为输入重新分块。每块取 B 的算术均值，复原到时间轴，最后按块宽等权平均。长时间段内重复出现的强响应会支撑中间的短时低分。',
    'context_rank':'以 B 为输入重新分块。对每一块宽，先算逐块 B 均值，再沿块序列求 R，随后插值复原并按块宽等权平均，记为 C。长短时间跨度都能依据自身的正常起伏幅度贡献相对异常度。',
    'context_or':'最终分数为 max(R(B),R(C))。C 先对 B 分块求均值，对各宽度的块均值序列分别求 R，再插值复原并按宽度等权平均。点异常和持续异常中任一方向的强证据都可以保留。',
    'context_both':'最终分数为 sqrt(R(B) × R(C))。C 先对 B 分块求均值，对各宽度的块均值序列分别求 R，再插值复原并按宽度等权平均。重视模型瞬时分数和长程邻域共同给出的证据。',
}
_FEATURE={
    'l':'L 为每个块内原始观测的算术均值，指示传感器进入少见的数值区间。',
    'd':'D 为当前块均值减上一块均值，沿有前驱的块计算稳健偏差后在首块补零。适合衡量相对常态运动的突变和工况切换。',
    'p':'P 为 2 倍当前块均值减前后两块均值之和，越界处复制端点。相邻块作双侧对照，抵消线性漂移并凸显脉冲和局部曲率。',
    'j':'J 先在原始时间轴上求一阶绝对差，第一项补零，再按差分右端所在块取均值。相邻块边界的变化仍计入，因而可测量震荡加剧或传感器卡死。',
}
_AGG={
    'm':'m 取各通道 |u| 最大值，保留单个或少数通道独有的极值。',
    'r':'r 取全通道 u 的均方根，兼顾反应强度和同时活动的通道占比。',
    'c':'c 取通道有符号 u 均值的绝对值，强调同向共振。',
    's':'s 取通道有符号 u 的总体标准差，即 sqrt(max(0,mean(u²)−mean(u)²))，突出通道间运动分化，单通道定义为零。',
}
_OP={
    'mean':'取 (a+b)/2，两个来源等权。',
    'both':'取 sqrt(a×b)，保留共同支持的时刻并减弱单边噪声。',
    'rms':'取 sqrt((a²+b²)/2)，鼓励互补的高响应。',
    'tail':'取 (−ln(1−a)−ln(1−b))/2，放大任一来源在自身分布中的稀有高值。',
    'peak':'取 max(a,b)，保留两者中更强的相对证据。',
    'harmonic':'取 2ab/(a+b)，对一边明显缺乏支持的时刻施加强惩罚。',
}
_GRID=('取全部 2 的非负整数次幂作为块宽 w，要求 4w 不超过评分段长度 n，始终包含 w=1。'
       '每个宽度从第 0 点起不重叠切块，尾块保留全部实际点。复原时把值放在块内首末索引的算术中点，'
       '在原时间轴线性插值，两端常值延拓。')
_LEAD=('使用同一个冻结检查点，整条评分段先在 1、2、4、8、16、32 倍网格上分别推理。'
       '各视图的重叠窗口先在各自网格内均匀平均 logit，再按真实块中心线性对齐到原时间步，两端常值延拓。'
       '记结果为 z_d，s_d=ln(1+exp(z_d))，B 为六个 s_d 的算术均值。'
       'R(v) 表示沿当前完整序列的中秩百分位，每点等于严格小于该值的个数加同值个数的一半，再除以序列长度。'
       '相等值同秩，常量为 0.5。全程离线，无正常参考前缀，不输入文件名、标签、异常比例或周期标注。')


def describe(key):
    """Exact Chinese specification including dependent rules, safe to HTML-escape."""
    text=[_LEAD]
    seen=set()
    def explain(name):
        if name in seen:return
        seen.add(name)
        pair=_parse(name)
        if pair:
            op,first,second=pair
            explain(first)
            explain(second)
            text.append(f'【{name}】固定两条规则 {first} 和 {second}。分别对各自的输出沿整段时间重新取 R，依次得到 a 和 b。'+_OP[op])
            return
        if name in _RULE:
            text.append(f'【{name}】'+(_GRID if name.startswith('context') else '')+_RULE[name])
            return
        selected=_GROUPS.get(name,_GROUPS['all_raw'])
        op='mean' if name in _GROUPS else ('peak' if name.endswith('_or') else 'both')
        features=''.join(s for k,s in _FEATURE.items() if any(v[0]==k for v in selected))
        reductions=''.join(s for k,s in _AGG.items() if any(v[1]==k for v in selected))
        terms='、'.join(v[0].upper()+v[1] for v in selected)
        text.append(f'【{name}】从未标准化的原始观测独立构造统计证据。'+_GRID+features+
            '每个宽度、每种统计量、每个通道独立处理。沿块轴减去中位数得 δ，取 median(|δ|) 为尺度 h。'
            '若 h 为零则改用 mean(|δ|)，仍为零取 1。计算 u=sign(δ)×ln(1+|δ|/h)。'
            +reductions+f'组合项为 {terms}。各项各自沿同一块宽的块序列取 R，随后复原到原时间轴。'
            '对每一项先将全部块宽等权平均，再把上述组合项等权平均得到 U。令 a=R(B)，b=R(U)。'+_OP[op])
    explain(key)
    return '\n\n'.join(text)
