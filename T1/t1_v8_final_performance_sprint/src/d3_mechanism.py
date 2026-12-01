"""Source-side fixed ablations and measured mean/variance/covariance effects."""
from v8lib import *
def generate():
 with core.numeric_lock():
  U=core.unit('H2');m=load_h2();a=core.arrays(R/'predictions/H2/FULL.npz');base=a['prediction'];rows=a['rows'];ids=a['ids'];labels=np.asarray(U['raw_labels'])[rows].astype(str)
  p,tr=emit(m,U['x'][rows],labels,'NO_COV');packet('H2','FULL_NO_COV',p,rows,ids,dict(variant='NO_COV',variance_ratio_retained=True,mean_drift_zero=True,calibration=tr))
  d=core.arrays(R/'predictions/H2/FULL_D3.npz')['prediction'];v=d.copy();f=m['features'];history=[]
  # Alternating positive-support gene-mean and per-cell panel-mass projections.
  for it in range(32):
   for state in sorted(set(labels)):
    rr=np.flatnonzero(labels==state);b=base[np.ix_(rr,f)].astype(float);z=v[np.ix_(rr,f)].astype(float);pos=b>0
    meanerror=z.mean(0)-b.mean(0);frac=pos.mean(0);shift=np.divide(meanerror,frac,out=np.zeros_like(frac),where=frac>0)
    z=np.where(pos,np.maximum(z-.5*shift,1e-7),0);lin=np.expm1(z);mass=np.expm1(b).sum(1);lin*=np.divide(mass,lin.sum(1),out=np.ones(len(mass)),where=lin.sum(1)>0)[:,None];v[np.ix_(rr,f)]=np.log1p(lin).astype('f4')
   history.append(dict(iteration=it,global_mean_shift_L2=float(np.linalg.norm(v.mean(0)-base.mean(0)))))
  packet('H2','FULL_D3_MEAN_CONTROL',v,rows,ids,dict(variant='D3_32STEP_MEAN_PROJECTION',iterations=32,damping=.5,source_support_preserved=True,untouched_genes_preserved=True,projection_history=history,caveat='Approximate mean constraint; achieved covariance is measured, not assumed unchanged'))
def diagnose():
 with core.numeric_lock():
  U=core.unit('H2');m=load_h2();xo,_,_,_=core.official(9.5);xp,_,_,_=core.official(8.5);legal=np.asarray(xo.mean(0)-xp.mean(0)).ravel();f=m['features'];genes=core.panel();globalrows=[];staterows=[];generows=[]
  for selector in ('FULL','TOPK','TRI3','ALPHA'):
   basepacket=core.arrays(R/'predictions/H2'/(selector+'.npz'));base=basepacket['prediction'];rows=basepacket['rows'];labels=np.asarray(U['raw_labels'])[rows].astype(str)
   variants=[selector+'_D3']+(['FULL_NO_COV','FULL_D3_MEAN_CONTROL'] if selector=='FULL' else [])
   for name in variants:
    p=core.arrays(R/'predictions/H2'/(name+'.npz'))['prediction'];ma=base.mean(0);mb=p.mean(0);dm=mb.astype(float)-ma;den=np.linalg.norm(dm)*np.linalg.norm(legal)
    rng=np.random.default_rng(771);ii=rng.integers(0,32285,2000);jj=rng.integers(0,32285,2000);rr=np.sort(rng.choice(len(p),512,replace=False));va=np.sqrt(abs(base[np.ix_(rr,ii)]-base[np.ix_(rr,jj)])).mean(0);vb=np.sqrt(abs(p[np.ix_(rr,ii)]-p[np.ix_(rr,jj)])).mean(0)
    globalrows.append(dict(window='H2',selector=selector,candidate=name,evidence_class='DEV',mean_shift_L2=float(np.linalg.norm(dm)),mean_shift_cosine_legal_global_velocity=float(dm@legal/den) if den else 0.,max_abs_gene_mean_shift=float(abs(dm).max()),changed_cells=int(np.any(p!=base,axis=1).sum()),changed_elements=int(np.count_nonzero(p!=base)),mean_shift_nonzero_genes=int(np.count_nonzero(dm)),source_only_variogram_change_RMS=float(np.sqrt(np.mean((vb-va)**2))),source_only_variogram_pairs=2000,interpretation='Source-side structure/shift, not target score or proof of pure covariance causality'))
    for g in range(32285):generows.append(dict(window='H2',selector=selector,candidate=name,gene=str(genes[g]),mean_before=float(ma[g]),mean_after=float(mb[g]),delta=float(dm[g])))
    for state in sorted(set(labels)):
     ix=np.flatnonzero(labels==state);a=base[np.ix_(ix,f)].astype(float);b=p[np.ix_(ix,f)].astype(float);key=m['mapping'].get(state,'parent:'+core.parent_of(state))
     if key not in m['groups'] or len(ix)<2:continue
     group=m['groups'][key];za=(a-a.mean(0))/group['sd']@m['basis'].T;zb=(b-b.mean(0))/group['sd']@m['basis'].T;ca=np.cov(za,rowvar=False);cb=np.cov(zb,rowvar=False)
     staterows.append(dict(window='H2',selector=selector,candidate=name,state=state,cells=len(ix),parent=core.parent_of(state),mean_shift_L2=float(np.linalg.norm(b.mean(0)-a.mean(0))),variance_change_L2=float(np.linalg.norm(b.var(0)-a.var(0))),rank8_covariance_change_Fro=float(np.linalg.norm(cb-ca)),cov_min_eigen=float(np.linalg.eigvalsh(cb).min()),cov_max_eigen=float(np.linalg.eigvalsh(cb).max()),reliability=float(group['reliability']),sd_ratio_median=float(np.median(group['ratio'])),transport_distance=float(np.linalg.norm(group['transport']-np.eye(8)))))
  core.table(R/'evidence/D3_MECHANISM.csv',globalrows);core.table(R/'evidence/D3_STATE_SECOND_ORDER.csv',staterows);core.table(R/'evidence/D3_PSEUDOBULK_SHIFT.csv',generows)
  # Disentangle the closure step using exact unprojected D3 definition on FULL.
  a=core.arrays(R/'predictions/H2/FULL.npz');base=a['prediction'];labels=np.asarray(U['raw_labels'])[a['rows']].astype(str);pre=base.copy()
  for state in sorted(set(labels)):
   rr=np.flatnonzero(labels==state);key=m['mapping'].get(state,'parent:'+core.parent_of(state))
   if key not in m['groups']:continue
   g=m['groups'][key];x=base[np.ix_(rr,f)].astype(float);z=(x-g['mu'])/g['sd'];q=z+(z@m['basis'].T@g['transport'].T-z@m['basis'].T)@m['basis'];proposed=g['mu']+q*g['sd']*g['ratio'];pre[np.ix_(rr,f)]=np.where(x>0,np.maximum(proposed,1e-7),0).astype('f4')
  after=core.arrays(R/'predictions/H2/FULL_D3.npz')['prediction'];core.json_out(R/'evidence/D3_CLOSURE_DECOMPOSITION.json',dict(mean_preclosure_shift_L2=float(np.linalg.norm(pre.mean(0)-base.mean(0))),mean_closure_shift_L2=float(np.linalg.norm(after.mean(0)-pre.mean(0))),mean_total_shift_L2=float(np.linalg.norm(after.mean(0)-base.mean(0))),mean_shift_additivity_vector_verified=bool(np.allclose((after.mean(0).astype(float)-pre.mean(0))+(pre.mean(0).astype(float)-base.mean(0)),after.mean(0).astype(float)-base.mean(0))),interpretation='Three vector norms do not add; nonlinear zero/clipping and mass closure affect mean even with drift0'))
def evaluate():
 for name in ('FULL_NO_COV','FULL_D3_MEAN_CONTROL'):score(R/'predictions/H2'/(name+'.npz'),'H2')
if __name__=='__main__':
 import sys
 {'generate':generate,'diagnose':diagnose,'score':evaluate}[sys.argv[1]]()
