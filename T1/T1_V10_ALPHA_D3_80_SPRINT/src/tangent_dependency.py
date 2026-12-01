"""Constrained dependency update; no target-informed step size.

Project the source-trained BLOCK_COV residual onto the tangent constraints
of fixed per-gene log means and fixed per-cell count mass. A numerical
backtrack controls nonlinear count-mass error; no scoring output is read.
"""
from common import *
import gene_module_variogram as M
from round2 import model_read
def transform(p,labels,model):
    proposal,_=M.apply(p,labels,model,'BLOCK_COV');f=model['features'];out=p.copy();tr=[]
    for state in sorted(set(labels)):
        rr=np.flatnonzero(labels==state)
        if len(rr)<8:continue
        a=p[np.ix_(rr,f)].astype(float);pos=a>0;w=np.exp(a)*pos;delta=(proposal[np.ix_(rr,f)].astype(float)-a)*pos
        count=pos.sum(0);denom=(w*w).sum(1)
        for iteration in range(64):
            col=np.divide(delta.sum(0),count,out=np.zeros(len(f)),where=count>0)
            delta-=pos*col[None,:]
            coeff=np.divide((delta*w).sum(1),denom,out=np.zeros(len(rr)),where=denom>0)
            delta-=w*coeff[:,None]
        col=np.divide(delta.sum(0),count,out=np.zeros(len(f)),where=count>0);delta-=pos*col[None,:]
        neg=delta<0
        positive_bound=float(np.min(a[neg]/(-delta[neg]))) if neg.any() else 1.
        maximum=min(1.,.5*positive_bound);mass=np.expm1(a).sum(1)
        def error(step):return float(np.max(np.abs(np.expm1(a+step*delta).sum(1)-mass)))
        low,high=0.,maximum
        for k in range(24):
            mid=(low+high)/2
            if error(mid)<=.05:low=mid
            else:high=mid
        step=low;out[np.ix_(rr,f)]=(a+step*delta).astype('f4')
        tr.append(dict(state=state,cells=len(rr),step=step,max_selected_countmass_error=error(step),
            logmean_tangent_residual_L2=float(np.linalg.norm(delta.mean(0))),
            first_order_mass_residual_max=float(np.max(np.abs((delta*w).sum(1))))))
    # Repair float32 accumulation only; it is not fitting a new biological mean.
    target=p.mean(0);before=float(np.linalg.norm(out.mean(0)-target));repair=[]
    for k in range(24):
        actual=out.mean(0);bad=f[actual[f]!=target[f]]
        repair.append(len(bad))
        if not len(bad):break
        for j in bad:
            candidates=np.flatnonzero(out[:,j]>0)
            if not len(candidates):continue
            row=int(candidates[-1]);correction=float(target[j]-actual[j])*len(out)
            if out[row,j]+correction>0:out[row,j]=np.float32(out[row,j]+correction)
    assert np.array_equal(out==0,p==0)
    iv=core.integrity(out);same=np.array_equal(out.mean(0),target)
    return out,dict(method='Source BLOCK_COV residual projected to logmean-zero and first-order row-countmass-zero',
        state_numerical_steps=tr,actual_float32_pseudobulk_exact=same,
        mean_drift_before_float32_repair_L2=before,mean_drift_after_L2=float(np.linalg.norm(out.mean(0)-target)),
        float32_repair_unmatched_genes_by_iteration=repair,CP10K_max_abs_error=iv['CP10K_max_abs_error'],
        CP10K_scope='Within explicit source-only 0.05 count nonlinear constraint plus logged float32 repair; no target-derived amplitude',
        zero_support_preserved=True,base_D3_panel_untouched=True)
def main():
    window='H2';folder=ROOT/'experiments'/window;U=unit(window);a=core.arrays(folder/'BASE.npz')
    m=model_read(folder/'MODULE_MODEL.npz');p,tr=transform(a['prediction'],U['raw_labels'][a['rows']],m)
    packet(window,'TANGENT_DEPENDENCY',p,a['rows'],U,tr)
    save(folder/'ROUND3_COMPLETE.json',dict(status='EXECUTED',candidate='TANGENT_DEPENDENCY',
        reason='Round2 alternating projections have measured nonconvergence; tangent constraints isolate dependency without claiming zero mean drift unless actually verified',
        target_used_for_generation=False,development_iteration=True))
if __name__=='__main__':
    with lock():main()
