"""Exact threshold grids of the frozen TimeRCD fast engine; vectorize event reductions."""
import numpy as np
import torch


def windows(a):
    edges = np.diff(np.pad(np.asarray(a, dtype=np.int8), (1,1)))
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def rates(tp, fp, positive):
    pred = tp + fp
    precision = np.divide(tp, pred, out=np.zeros_like(tp, dtype=float), where=pred>0)
    recall = tp / positive if positive else np.zeros_like(precision)
    denom = positive + pred
    f1 = np.divide(2*tp, denom, out=np.zeros_like(precision), where=denom>0)
    return precision, recall, f1


def standard(self, true_labels, anomaly_scores, threshold=None, **kwargs):
    if threshold is not None:
        return self.metric_standard_F1(true_labels, anomaly_scores, threshold)
    y = np.asarray(true_labels)==1
    score = np.asarray(anomaly_scores)
    thresholds = np.quantile(score, np.linspace(0.5, 1, 500))
    pos, neg = np.sort(score[y]), np.sort(score[~y])
    tp = len(pos)-pos.searchsorted(thresholds, 'left')
    fp = len(neg)-neg.searchsorted(thresholds, 'left')
    precision, recall, f1 = rates(tp, fp, len(pos))
    constant = (tp+fp == len(y)) | (tp+fp == 0)
    f1[constant] = recall[constant] = precision[constant] = 0
    i=int(f1.argmax())
    return dict(F1=f1[i], Recall=recall[i], Precision=precision[i])


def adjusted(self, label, score, preds=None, **kwargs):
    if preds is not None:
        return self.metric_PointF1PA(label,score,preds)
    y = np.asarray(label)==1
    score = np.asarray(score)
    q = np.arange(0.7, 0.99, 0.001)
    thresholds = np.quantile(score, q)
    neg = np.sort(score[~y])
    fp = len(neg)-neg.searchsorted(thresholds,'right')
    a,b = windows(y)
    maxima = np.asarray([score[s:e].max() for s,e in zip(a,b)])
    order = np.argsort(maxima)
    prefix = np.r_[0,np.cumsum((b-a)[order])]
    tp = prefix[-1]-prefix[np.searchsorted(maxima[order],thresholds,'right')]
    # In the upstream backward fill range(i, 0, -1), index zero is excluded.
    if y[0]:
        tp -= ((score[0]<=thresholds)&(maxima[0]>thresholds)).astype(tp.dtype)
    positive = int(y.sum())
    precision,recall,f1 = rates(tp,fp,positive)
    i = int(f1.argmax())
    return dict(thre_PA=thresholds[i], ACC_PA=(tp[i]+len(neg)-fp[i])/len(y),
                P_PA=precision[i], R_PA=recall[i], F1_PA=f1[i], quantile=q[i])


def overlap(outer, inner, prefix, weighted):
    a,b=outer
    c,d=inner
    lengths=b-a
    cardinality=c.searchsorted(b,'left')-d.searchsorted(a,'right')
    active=cardinality>0
    if not active.any():
        return 0.
    n=lengths[active]
    omega=(prefix[b[active]]-prefix[a[active]]) / n
    weights = n if weighted else 1
    terms=((n-1)/n)**(cardinality[active]-1) * omega * weights
    if weighted:
        # The reference two-pointer loop visits at most the first outer window
        # starting after the last inner window. Its denominator follows that visit.
        stop=min(len(a),int(a.searchsorted(d[-1],'left'))+1)
        denom=lengths[:stop].sum()
    else:
        denom=len(a)
    return terms.sum(dtype=np.float64)/denom


def temporal(self, labels, scores, use_parallel=True, parallel_method='chunked', chunk_size=10,
             max_workers=8, n_splits=1500):
    if not use_parallel or parallel_method!='chunked':
        return self._original_temporal(labels,scores,use_parallel,parallel_method,chunk_size,max_workers,n_splits)
    y=np.asarray(labels)==1
    score=torch.as_tensor(np.asarray(scores),dtype=torch.float32)
    thresholds=torch.unique(torch.quantile(score,torch.linspace(0,1,steps=n_splits)),sorted=True)
    sc=score.numpy()
    real=windows(y)
    truth_prefix=np.r_[0,np.cumsum(y,dtype=np.int64)]
    prec=np.zeros(len(thresholds),dtype=np.float32)
    recall=np.ones_like(prec)
    for i,th in enumerate(thresholds.numpy()):
        pred=sc>th
        if not np.any(pred) and not real[0].size:
            prec[i]=1
            continue
        if not np.any(pred) or not real[0].size:
            continue
        pred_w=windows(pred)
        pred_prefix=np.r_[0,np.cumsum(pred,dtype=np.int64)]
        p=overlap(pred_w,real,truth_prefix,True)
        r=overlap(real,pred_w,pred_prefix,False)
        prec[i]=p
        recall[i]=r if p or r else 1.
    pp,rr=torch.from_numpy(prec),torch.from_numpy(recall)
    f1=2*pp*rr/(pp+rr)
    index=int(torch.argmax(f1))
    thresh=float(thresholds[index])
    return dict(thre_T=thresh,ACC_T=np.mean(y==(sc>thresh)),P_T=float(pp[index]),
                R_T=float(rr[index]),F1_T=float(f1[index]))


def install():
    from evaluation.basic_metrics import basic_metricor
    if hasattr(basic_metricor, '_original_temporal'):
        return
    basic_metricor._original_temporal=basic_metricor.metric_F1_T
    basic_metricor.metric_F1_T=temporal
    basic_metricor.metric_standard_F1_chunked=standard
    basic_metricor.metric_PointF1PA_chunked=adjusted
