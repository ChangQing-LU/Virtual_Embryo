"""No truth or scoring: compare official-WT null references and safe B1."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import csv,json,hashlib
from pathlib import Path
import numpy as np
import anndata as ad
ROOT=Path(__file__).resolve().parents[1];HOME=ROOT.parents[1]
OLD=HOME/'projects/t3_p3_final_breakthrough_20261119/predictions'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
files={'B0_WT_identity':OLD/'B0_WT_identity_P3_Ctnnb1.h5ad','FINAL_SAFE_B1':ROOT/'predictions/FINAL_SAFE_CANDIDATE.h5ad','B2_null_control':OLD/'B2_Moment_null_P3_Ctnnb1.h5ad'}
loaded={name:ad.read_h5ad(p) for name,p in files.items()}
base=loaded['B0_WT_identity'];wt=np.asarray(base.X,float);coords=base.obsm['spatial_3D'];C=np.cov(wt,rowvar=False)
with np.load(HOME/'arginine/ctrltrans/runs/research_v329_p1_to_p2_20261118/seed3281811_inference.npz',allow_pickle=False) as z:states=z['states']
assert len(states)==len(wt)
rows=[];gene_rows=[];state_rows=[]
for name,a in loaded.items():
 assert list(a.var_names)==list(base.var_names) and np.array_equal(coords,a.obsm['spatial_3D'])
 x=np.asarray(a.X,float);d=(x>0).mean(0);m=x.mean(0);pos=np.divide(m,d,out=np.zeros_like(m),where=d>0);q=np.cov(x,rowvar=False)
 rows.append(dict(candidate=name,path=str(files[name]),sha256=sha(files[name]),cells=len(x),genes=x.shape[1],X_dtype=str(a.X.dtype),finite=bool(np.isfinite(x).all()),nonnegative=bool((x>=0).all()),zero_fraction=float((x==0).mean()),mean_log_expression=float(x.mean()),cell_total_mean=float(x.sum(1).mean()),cell_total_SD=float(x.sum(1).std()),gene_mean_L2_vs_WT=float(np.linalg.norm(x.mean(0)-wt.mean(0))),detection_L2_vs_WT=float(np.linalg.norm(d-(wt>0).mean(0))),covariance_relative_Frobenius_vs_WT=float(np.linalg.norm(q-C)/np.linalg.norm(C)),coordinates_exact_WT=True,carrier_state_mixture_exact=True,identified_Ctnnb1_response=False,hidden_target_performance='UNKNOWN'))
 for j,g in enumerate(a.var_names):gene_rows.append(dict(candidate=name,gene=str(g),mean_log=float(m[j]),detection=float(d[j]),conditional_positive_mean=float(pos[j]),WT_mean=float(wt[:,j].mean()),WT_detection=float((wt[:,j]>0).mean())))
 for s in np.unique(states):state_rows.append(dict(candidate=name,state=int(s),cells=int((states==s).sum()),fraction=float((states==s).mean()),scope='fixed WT carrier state labels; no inferred KO composition'))
write(ROOT/'P3_BASELINE_COMPARISON.csv',rows)
write(ROOT/'diagnostics/SAFE_GENE_DISTRIBUTION_COMPARISON.csv',gene_rows)
write(ROOT/'diagnostics/SAFE_STATE_MIXTURE_REFERENCE.csv',state_rows)
dump=dict(scope='three official-WT/null references; no hidden target read',B1_B2_expression_equal=bool(np.array_equal(loaded['FINAL_SAFE_B1'].X,loaded['B2_null_control'].X)),candidate_count=1,null_reference_count=2,rows=rows)
(ROOT/'diagnostics/SAFE_DISTRIBUTION_COMPARISON.json').write_text(json.dumps(dump,indent=2)+'\n')
print(json.dumps(rows,indent=2))
