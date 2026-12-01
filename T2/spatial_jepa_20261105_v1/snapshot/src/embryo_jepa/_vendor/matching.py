"""Numerical functions extracted unchanged; provenance is recorded in SOURCES.json."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

def neighbors(query, reference, self_ids, k=15, reference_ids=None):
    query,reference=np.asarray(query,dtype=float),np.asarray(reference,dtype=float)
    self_ids=np.asarray(self_ids,dtype=np.int64)
    ids=np.arange(len(reference)) if reference_ids is None else np.asarray(reference_ids,dtype=np.int64)
    if len(ids)!=len(reference) or len(set(ids.tolist()))!=len(ids) or len(self_ids)!=len(query):
        raise ValueError('Unique reference identities required')
    if k<1 or k>=len(reference) or query.shape[1]!=3 or reference.shape[1]!=3:
        raise ValueError('Invalid spatial neighbor request')
    if not np.isfinite(query).all() or not np.isfinite(reference).all(): raise ValueError('Nonfinite coordinates')
    tree=cKDTree(reference)
    distances,rough=tree.query(query,k=k+1,workers=1)
    output=np.empty((len(query),k),dtype=np.int64)
    radii=[]
    for row,(q,d,initial) in enumerate(zip(query,distances,rough)):
        radius=float(d[-1])+8*np.finfo(float).eps*max(float(d[-1]),1.)
        candidate=np.unique(np.r_[initial,tree.query_ball_point(q,radius)]).astype(np.int64)
        candidate=candidate[ids[candidate]!=self_ids[row]]
        distance=np.sum((reference[candidate]-q)**2,axis=1)
        ordered=np.lexsort((ids[candidate],distance))
        output[row]=candidate[ordered[:k]]
        radii.append(float(np.sqrt(distance[ordered[k-1]])))
    if np.any(ids[output]==self_ids[:,None]): raise ValueError('Self identity entered spatial query')
    return output,dict(k=k,self_excluded=True,mean_kth_distance=float(np.mean(radii)),
                       tie_break='numeric immutable source-row identity')

def normalized_cost(query, carriers):
    cost=cdist(query,carriers,metric='sqeuclidean')
    positive=cost[cost>0]
    scale=float(np.median(positive)) if len(positive) else 1.
    if not np.isfinite(cost).all(): raise ValueError('Nonfinite assignment cost')
    return cost/scale,scale

def assign_coordinates(slots, assignment):
    """Keep expression row order; move each whole cell to its assigned slot."""
    assignment=np.asarray(assignment,dtype=np.int64)
    if not np.array_equal(np.sort(assignment),np.arange(len(slots))): raise ValueError('Not a permutation')
    output=np.empty_like(slots)
    output[assignment]=slots
    return output
