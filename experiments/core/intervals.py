"""Use ordered interval endpoints to evaluate the same affiliation and flat range metrics."""
import importlib
import numpy as np

def nonempty_intersections(intervals,zones):
    if not intervals:return [[] for _ in zones]
    starts=np.array([e[0] for e in intervals]);ends=np.array([e[1] for e in intervals])
    a=np.array([z[0] for z in zones]);b=np.array([z[1] for z in zones])
    left=ends.searchsorted(a,'right');right=starts.searchsorted(b,'left')
    return [[(max(lo,i),min(hi,j)) for i,j in intervals[l:r]]
            for (lo,hi),l,r in zip(zones,left,right)]

def binary_events(values):
    marks=np.diff(np.r_[False,np.asarray(values)>0,False].astype(np.int8))
    return list(zip(np.flatnonzero(marks==1).tolist(),np.flatnonzero(marks==-1).tolist()))

def flat_range(grader,labels,preds,alpha):
    assert grader.bias=='flat'
    truth=grader.range_convers_new(labels);pred=grader.range_convers_new(preds)
    if not truth:return (0,0,0)
    true=np.asarray(truth);start,end=true.T
    index=np.r_[0,np.cumsum(preds,dtype=np.int64)]
    hit=index[end+1]-index[start]
    exist=float(np.count_nonzero(hit))/len(truth)
    if pred:
        a,b=np.asarray(pred).T
        k=a.searchsorted(end,'right')-b.searchsorted(start,'left')
        density=hit/(end-start+1)
        overlap=float(np.divide(density,k,out=np.zeros_like(density),where=k>0).mean())
    else:overlap=0.
    return alpha*exist+(1-alpha)*overlap,exist,overlap

def install(paper):
    root='evaluation' if paper else 'TSB_AD.evaluation'
    # Only the outer ground-truth-zone partition may elide empty intersections.
    # The inner recall integrals retain the upstream representation including None.
    m=importlib.import_module(root+'.affiliation.metrics')
    g=importlib.import_module(root+'.affiliation.generics')
    m.affiliation_partition=nonempty_intersections;g.convert_vector_to_events=binary_events
    if not paper:importlib.import_module(root+'.basic_metrics').basic_metricor.range_recall_new=flat_range

