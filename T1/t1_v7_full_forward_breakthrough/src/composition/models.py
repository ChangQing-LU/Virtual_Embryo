"""Source-only composition models; numerical callers must hold V7 numeric.lock."""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import logsumexp
from scipy.stats import rankdata
from core import parent_of, PARENT_ORDER
PARENTS=tuple(PARENT_ORDER)
GROUP={'CM':0,'Endocardium':0,'Epicardium':0,'Endothelial':0,'ST':0,
       'Blood':1,'Macrophage':1,'NCC':2,'Epithelium':3,'Endoderm':4,'Hepatocyte':4}
GROUP_INDEX=np.array([GROUP[p] for p in PARENTS],int)

def parent_counts(names,counts):
    out=np.zeros(len(PARENTS));unknown=0.
    for name,c in zip(names,counts):
        p=parent_of(name)
        if p in PARENTS:out[PARENTS.index(p)]+=float(c)
        else:unknown+=float(c)
    return out,unknown

def norm(x):
    x=np.asarray(x,float)
    assert np.isfinite(x).all() and (x>=0).all() and x.sum()>0
    return x/x.sum()

def progress(k,fraction):
    return float(fraction) if abs(k)<1e-10 else float(np.expm1(-k*fraction)/np.expm1(-k))

def ratio_from_k(k):
    return 1. if abs(k)<1e-10 else float(k/(-np.expm1(-k)))

def progress_record(ratio,fraction,supported):
    """r=speed ratio, k=shape, alpha=progress; defaults have no measured k/r."""
    if not supported or not np.isfinite(ratio) or ratio<=0:
        return dict(alpha=float(fraction),k=None,r=None,raw_r=None if not np.isfinite(ratio) else float(ratio),
                    supported=False,status='DEFAULT_NO_POSITIVE_IDENTIFIABLE_SPEED')
    r=float(np.clip(ratio,.59,1.58))
    k=float(brentq(lambda z:ratio_from_k(z)-r,-1.5,1.5,xtol=1e-13))
    status='LOWER_CLIP' if r==.59 else ('UPPER_CLIP' if r==1.58 else 'INTERIOR')
    return dict(alpha=progress(k,fraction),k=k,r=r,raw_r=float(ratio),supported=True,status=status)

def rank_log_multiplier(alpha,supported):
    """Exact ties share average ranks; unsupported parents remain neutral."""
    alpha=np.asarray(alpha,float);supported=np.asarray(supported,bool)
    out=np.zeros(len(alpha));mask=supported & np.isfinite(alpha)
    if mask.any():
        ranks=rankdata(alpha[mask],method='average')
        v=2*(ranks-.5)/len(ranks)-1
        out[mask]=v-v.mean()
    for a in np.unique(alpha[mask]):assert len(np.unique(out[mask & (alpha==a)]))==1
    return out

def rank_prior(source,alpha,supported):
    return norm(np.asarray(source)*np.exp(rank_log_multiplier(alpha,supported)))

def fit_hierarchical(rows):
    """One fixed hierarchical MAP multinomial model; no target tuning.

    logits=parent intercept+external offset+time*(group slope+parent residual).
    Jeffreys .5 smoothing, n cap512, equal study-stage weight. Libraries are
    measurement rows, never assumed independent animals or tracked lineages.
    """
    counts=np.asarray([r['counts'] for r in rows],float);n=counts.sum(1)
    assert (n>0).all()
    smooth=(counts+.5)/(n[:,None]+.5*counts.shape[1]);weight=np.minimum(n,512.)
    keys=[(r['domain'],float(r['stage'])) for r in rows]
    for key in set(keys):
        ix=np.array([k==key for k in keys]);weight[ix]/=ix.sum()
    weight=weight/weight.sum()*len(set(keys))
    t=np.array([(float(r['stage'])-8.5)/6 for r in rows]);ext=np.array([float(r['domain']=='external') for r in rows])
    P=counts.shape[1];G=int(GROUP_INDEX.max())+1;init=np.zeros(3*P+G)
    init[:P]=np.log(np.average(smooth,axis=0,weights=weight));init[:P]-=init[:P].mean()
    def unpack(v):return v[:P],v[P:2*P],v[2*P:3*P],v[3*P:]
    def objective(v):
        a,d,r,g=unpack(v);slope=g[GROUP_INDEX]+r
        logits=a[None,:]+ext[:,None]*d[None,:]+t[:,None]*slope[None,:]
        lp=logits-logsumexp(logits,axis=1,keepdims=True);e=weight[:,None]*(np.exp(lp)-smooth)
        loss=-float((weight[:,None]*smooth*lp).sum())+.5*(.05*(a@a)+.5*(d@d)+2.*(r@r)+.25*(g@g))
        grad_s=(t[:,None]*e).sum(0)
        return loss,np.r_[e.sum(0)+.05*a,(ext[:,None]*e).sum(0)+.5*d,grad_s+2.*r,
                          np.bincount(GROUP_INDEX,weights=grad_s,minlength=G)+.25*g]
    initial=float(objective(init)[0])
    opt=minimize(objective,init,jac=True,method='L-BFGS-B',options={'maxiter':160,'ftol':1e-12,'gtol':1e-7,'maxls':30})
    a,d,r,g=unpack(opt.x);slope=(g[GROUP_INDEX]+r)/6
    assert np.isfinite(slope).all() and opt.fun<=initial+1e-9
    return dict(slope_per_day=slope.tolist(),intercept=a.tolist(),external_offset=d.tolist(),
                parent_residual_over6=r.tolist(),group_slope_over6=g.tolist(),initial_objective=initial,
                final_objective=float(opt.fun),iterations=int(opt.nit),converged=bool(opt.success),
                optimizer_message=str(opt.message),gradient_max_abs=float(np.abs(opt.jac).max()),
                parameter_count=len(opt.x),training_rows=len(rows),study_stage_count=len(set(keys)),
                likelihood='weighted multinomial; Jeffreys .5; n cap512; equal study-stage weighting',
                penalties={'intercept':.05,'external_offset':.5,'parent_slope':2.,'group_slope':.25},fitted_new=True)

def forecast(source,model,horizon):
    shift=np.asarray(model['slope_per_day'])*horizon
    return norm(np.asarray(source)*np.exp(shift-shift.max()))

def quota_mass(names,caps,parent_pred):
    source,unknown=parent_counts(names,caps);mass=np.zeros(len(names));mapped_fraction=source.sum()/sum(caps)
    for i,n in enumerate(names):
        p=parent_of(n)
        if p in PARENTS and source[PARENTS.index(p)]>0:
            mass[i]=mapped_fraction*float(parent_pred[PARENTS.index(p)])*caps[i]/source[PARENTS.index(p)]
        elif p not in PARENTS:mass[i]=caps[i]/sum(caps)
    return mass
