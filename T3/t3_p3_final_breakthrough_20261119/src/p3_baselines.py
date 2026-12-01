"""Build P3 fallback artifacts from official WT and frozen P1-only teacher.

No target arrays, held KO data, competition API, uploads or scoring calls.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
import json,hashlib,csv,datetime,sys,importlib.util
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse

LAB=Path(__file__).resolve().parents[1];HOME=LAB.parents[1];ROOT=HOME/'arginine/ctrltrans'
cfg=json.loads((LAB/'configs/baseline_protocol.json').read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def save(p,x):
 with (LAB/p).open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
seed=cfg['seed']
inputs={
 'WT':HOME/'datasets/official/E8.75.h5ad',
 'P1_checkpoint':ROOT/f'runs/research_v328_p1_trainable_generator_20261118/seed{seed}/checkpoint_6000.npz',
 'P1_representation':ROOT/f'runs/research_v328_p1_trainable_generator_20261118/seed{seed}/representation.npz',
 'WT_cache':ROOT/f'runs/research_v329_p1_to_p2_20261118/seed{seed}_inference.npz',
 'WT_carrier_identity':ROOT/'runs/research_v329_p1_to_p2_20261118/query_carrier.npz',
 'original_V330_prediction':ROOT/f'runs/research_v330_neural_ot_20261118/seed{seed}_WT_decoder_raw.h5ad',
 'P3_panel':HOME/cfg['panel'],
 'cached_official_index':HOME/'datasets/official/p3_20261028/index.json',
 'public_data_page':LAB/'data_manifest/data.public.txt',
 'official_local_checker':HOME/'projects/veckit/score_h5ad.py'}
identities={k:dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for k,p in inputs.items()}
allowed=set(str(p.resolve()) for p in inputs.values())
events=[]
def numeric(p,keys):
 p=Path(p).resolve()
 if str(p) not in allowed and LAB not in p.parents:raise PermissionError('P3 numeric allowlist: '+str(p))
 with np.load(p,allow_pickle=False) as z:
  events.append(dict(path=str(p),members=list(keys)))
  return {k:z[k] for k in keys}
genes=inputs['P3_panel'].read_text().splitlines();assert len(genes)==500 and len(set(genes))==500
index=json.loads(inputs['cached_official_index'].read_text());spec=index[cfg['board']]
public=inputs['public_data_page'].read_text().splitlines();i=public.index('T3:bcatenin')
current_ng=int(public[i+1].replace(',',''));bounds=public[i+2].replace(',','').split('-')
current_lo,current_hi=map(int,bounds)
assert current_ng==spec['n_genes']==500
assert (current_lo,current_hi)==(spec['min_cells'],spec['max_cells'])
assert current_lo<=cfg['n_cells']<=current_hi
save('data_manifest/P3_CURRENT_PUBLIC_CONTRACT.json',dict(board=cfg['board'],
    n_genes=current_ng,min_cells=current_lo,max_cells=current_hi,coords='spatial_3D',
    origin='Current official public Data page table, cross-checked downloaded official index',
    current_page_sha256=sha(inputs['public_data_page']),cached_index_sha256=sha(inputs['cached_official_index']),
    machine_index_refresh='Public index request returned 403; no retry/bypass. Current official HTML table remains authoritative.',
    max_file_bytes=1200*1000*1000,panel_sha256=sha(inputs['P3_panel'])))
carrier=numeric(inputs['WT_carrier_identity'],['x','coords','genes','carrier_rows','protected'])
assert np.array_equal(carrier['genes'],genes)
# Slice original official WT; never read the parent response member of NPZ.
a=ad.read_h5ad(inputs['WT'],backed='r')
try:
 rows=carrier['carrier_rows'];order=np.argsort(rows);sortedrows=rows[order]
 gix=a.var_names.get_indexer(genes);assert np.min(gix)>=0
 xx=a.X[sortedrows,:]
 if sparse.issparse(xx):xx=xx.toarray()
 wx=np.asarray(xx[:,gix],dtype=np.float32)[np.argsort(order)]
 coords=np.asarray(a.obsm['spatial_3D'][rows],dtype=np.float32)
finally:a.file.close()
assert np.array_equal(wx,carrier['x']) and np.array_equal(coords,carrier['coords'])
cache=numeric(inputs['WT_cache'],['wt_logits','wt_value','gate','eps','latent','states'])
ck=numeric(inputs['P1_checkpoint'],['log_sd'])
sd=np.exp(np.clip(ck['log_sd'][0],-2,1.5))
lg=cache['wt_logits'].astype(np.float32);mu=cache['wt_value'].astype(np.float32)
def emit(dl,dv):
 l=np.clip(lg+dl,-14,14).astype(np.float32);v=np.clip(mu+dv,.05,12).astype(np.float32)
 y=((cache['gate']<1/(1+np.exp(-l)))*np.clip(v+sd*cache['eps'],.01,12)).astype(np.float32)
 y[:,carrier['protected']]=wx[:,carrier['protected']]
 return y
b1=emit(np.zeros_like(lg),np.zeros_like(mu));b2=emit(np.zeros_like(lg),np.zeros_like(mu))
old=ad.read_h5ad(inputs['original_V330_prediction'])
assert np.array_equal(b1,np.asarray(old.X)) and np.array_equal(b2,b1)
assert np.array_equal(old.obsm['spatial_3D'],coords)
save('manifests/P3_GENERATION_FROZEN.json',dict(time=datetime.datetime.now().astimezone().isoformat(),
    inputs=identities,code_sha256=sha(__file__),config_sha256=sha(LAB/'configs/baseline_protocol.json'),
    protocol=cfg,numeric_accessed_members=events,WT_identity_verified=True,
    V330_expression_bitwise_replay=True,Moment_null_bitwise_equal=True,
    row_selection='Frozen original V330 carrier row identities; historical development selection disclosed. No new seed/order/target selection.',
    external_response_read=False,P2_validation_truth_read=False,hidden_test_truth_read=False))
specmod=importlib.util.spec_from_file_location('frozen_veckit_format',inputs['official_local_checker'])
checker=importlib.util.module_from_spec(specmod);specmod.loader.exec_module(checker)
records=[]
for name,y,method in [('B0_WT_identity',wx,'matched official WT identity'),
                      ('B1_V330_WT_decoder',b1,'frozen V330 WT decoder raw'),
                      ('B2_Moment_null',b2,'zero response Moment Head; equivalent to B1')]:
 p=LAB/'predictions'/(name+'_P3_Ctnnb1.h5ad');assert not p.exists()
 out=ad.AnnData(y.copy(),obs=pd.DataFrame(index=[f'pred_{i:06d}' for i in range(len(y))]),var=pd.DataFrame(index=genes))
 out.obsm['spatial_3D']=coords.copy()
 out.uns.update(board='T3:bcatenin',prediction_target='Ctnnb1',development_stage='E8.75',
                method=method,learned_condition='WT',target_response='NULL_UNIDENTIFIED',
                seed=seed,source_eligibility='official P1/WT only, no external KO response',
                official_score_known=False,formal_submission_approved=False)
 out.write_h5ad(p,compression='gzip')
 # Use the frozen official public scorer loader ONLY; no task metrics, target,
 # reference arrays or scoring functions are called.
 yy,cc,ct,reopened=checker._prediction(p,genes,need_coords=True,allow_reorder=False)
 checks=dict(exact_panel_order=list(reopened.var_names)==genes,X_float32=str(reopened.X.dtype)=='float32',
    finite=bool(np.isfinite(yy).all()),nonnegative=bool((yy>=0).all()),
    coords_shape=list(cc.shape)==[cfg['n_cells'],3],coords_float32=str(cc.dtype)=='float32',
    valid_cell_count=current_lo<=len(yy)<=current_hi,no_celltype_dependency='celltype' not in reopened.obs,
    expression_exact=bool(np.array_equal(yy,y)),file_size_valid=p.stat().st_size<1200*1000*1000)
 assert all(checks.values()),checks
 records.append(dict(name=name,board=cfg['board'],path=str(p),sha256=sha(p),bytes=p.stat().st_size,
    cells=len(yy),genes=len(genes),checks=checks,format_status='PASS_FROZEN_OFFICIAL_LOADER_AND_CURRENT_PUBLIC_CONTRACT',
    official_server_upload=False,scored=False,distinct_expression_candidate=(name!='B2_Moment_null'),
    equivalent_to='B1_V330_WT_decoder' if name=='B2_Moment_null' else None))
 print('P3 BASELINE',name,records[-1]['sha256'],'PASS',flush=True)
save('diagnostics/P3_BASELINE_FORMAT_CHECK.json',dict(records=records,checker_sha256=sha(inputs['official_local_checker']),
    official_scorer_commit=cfg['scorer_commit'],new_challenge_metric_calls=0,
    online_format_uploads=0,scored_submissions=0,opt_in_actions=0))
print('P3 BASELINE DELIVERY COMPLETE',flush=True)
