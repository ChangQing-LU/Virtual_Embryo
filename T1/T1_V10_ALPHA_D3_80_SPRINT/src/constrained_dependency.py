"""Round2: preserve frozen D3 marginals while changing dependency.

Predeclared after initial H2 development scores exposed direction drift.
This is not independent validation. No historical target enters the transform.
"""
from common import *
import gene_module_variogram as M
def copula(p,labels,model):
    proposed,tr=M.apply(p,labels,model,'BLOCK_COV');out=p.copy();f=model['features']
    for state in sorted(set(labels)):
        rr=np.flatnonzero(labels==state)
        if len(rr)<8:continue
        # Existing positive support fixed. Reassign only positive values within
        # the same actual fine state, preserving each original marginal exactly.
        for j in f:
            valid=rr[p[rr,j]>0]
            if len(valid)<8:continue
            order=valid[np.argsort(proposed[valid,j],kind='stable')]
            out[order,j]=np.sort(p[valid,j],kind='stable')
    before=out.mean(0)-p.mean(0)
    # Row panel mass restoration is necessary for the actual output contract;
    # report its effect instead of asserting perfect marginal preservation.
    for lo in range(0,len(p),128):
        old=np.expm1(p[lo:lo+128,f].astype(float));new=np.expm1(out[lo:lo+128,f].astype(float))
        new*=np.divide(old.sum(1),new.sum(1),out=np.ones(len(new)),where=new.sum(1)>0)[:,None]
        out[lo:lo+128,f]=np.log1p(new).astype('f4')
    assert np.array_equal(out==0,p==0)
    return out,dict(method='positive-support within-fine-state marginal rank calibration + original per-row panel mass',
        preclosure_mean_drift_L2=float(np.linalg.norm(before)),postclosure_mean_drift_L2=float(np.linalg.norm(out.mean(0)-p.mean(0))),
        zero_support_preserved=True,base_D3_panel_untouched=True,source_model=tr)
def balance(p,labels,model):
    proposed,tr=M.apply(p,labels,model,'BLOCK_COV');out=proposed.copy();f=model['features'];convergence=[]
    # Preserve original selected-panel log pseudobulk of each actual fine state
    # while restoring each original row's count mass.  No target means used.
    for state in sorted(set(labels)):
        rr=np.flatnonzero(labels==state)
        if len(rr)<8:continue
        a=p[np.ix_(rr,f)].astype(float);b=out[np.ix_(rr,f)].astype(float)
        mass=np.expm1(a).sum(1);mu=a.mean(0);positive=a>0
        for iteration in range(48):
            current=b.mean(0);gain=np.divide(mu,current,out=np.ones_like(mu),where=current>1e-12)
            b*=np.clip(gain,.8,1.25)[None,:]
            lin=np.expm1(b);lin*=np.divide(mass,lin.sum(1),out=np.ones(len(rr)),where=lin.sum(1)>0)[:,None]
            b=np.log1p(lin);b[~positive]=0
        out[np.ix_(rr,f)]=b.astype('f4')
        convergence.append(dict(state=state,cells=len(rr),logmean_residual_L2=float(np.linalg.norm(b.mean(0)-mu)),iterations=48))
    assert np.array_equal(out==0,p==0)
    return out,dict(method='48 alternating source-logmean/per-row-panel-count-mass projections',
        postclosure_mean_drift_L2=float(np.linalg.norm(out.mean(0)-p.mean(0))),per_state=convergence,
        zero_support_preserved=True,base_D3_panel_untouched=True,source_model=tr)
def moment_selection(U,q,embedding):
    """Bounded diversity selection constrained to each original top-k stratum.

    90% retain; remaining representatives from nearest low-dimensional pairs,
    with greedy mean+covariance error to the original top-k source target.
    """
    out=[]
    for s,n in enumerate(q):
        n=int(n);members=np.flatnonzero(U['labels']==s)
        if not n:continue
        order=members[np.argsort(-U['wf'][members],kind='stable')]
        original=order[:n]
        if n<20 or len(members)<=n:out.extend(original);continue
        retain=max(1,int(np.ceil(.9*n)));chosen=list(original[:retain]);candidates=order[retain:min(len(order),n*2)]
        a=embedding[members,:8];center=embedding[original,:8].mean(0);scale=np.maximum(a.std(0),.2)
        target=(embedding[original,:8]-center)/scale
        # Linear and diagonal-quadratic sufficient features protect state mean
        # and avoid maximising variance without a prediction target.
        targetphi=np.c_[target,.25*target*target];targetsum=targetphi.sum(0)
        z=(embedding[chosen,:8]-center)/scale;current=np.c_[z,.25*z*z].sum(0)
        z=(embedding[candidates,:8]-center)/scale;phi=np.c_[z,.25*z*z]
        used=np.zeros(len(candidates),bool)
        for k in range(n-retain):
            residual=(targetsum-current)/(n-len(chosen))
            error=((phi-residual)**2).sum(1);error[used]=np.inf
            j=int(error.argmin());used[j]=True;chosen.append(int(candidates[j]));current+=phi[j]
        out.extend(chosen)
    return core.canonical(out,U['ids'])
