"""Replay frozen B1 from explicitly allowed WT cached members and copy original bytes.
No parent KO/response NPZ members, hidden truth, fitting, task metrics or APIs.
This is frozen WT-cache replay, NOT a bare-checkpoint end-to-end rebuild.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import datetime,hashlib,importlib.util,json,shutil,subprocess,time
from pathlib import Path
import numpy as np
import anndata as ad
from scipy import sparse
ROOT=Path(__file__).resolve().parents[1];HOME=ROOT.parents[1]
OLD=HOME/'projects/t3_p3_final_breakthrough_20261119'
OUT=ROOT/'agents/safe'
EXPECTED='5330f85b24e5f61f5880a967c78a3dfe935443a9f69dac610f52415e421b9687'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def put(path,obj):Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def git(repo,args):
 p=subprocess.run(['git','-C',str(repo),*args],text=True,capture_output=True)
 return dict(returncode=p.returncode,stdout=p.stdout.strip(),stderr=p.stderr.strip())
def main():
 start=time.monotonic();OUT.mkdir(exist_ok=True,parents=True)
 frozenpath=OLD/'manifests/P3_GENERATION_FROZEN.json';fr=json.loads(frozenpath.read_text());inputs=fr['inputs'];events=[]
 allowed={
  'WT_cache':{'wt_logits','wt_value','gate','eps'},
  'P1_checkpoint':{'log_sd'},
  'WT_carrier_identity':{'x','coords','genes','carrier_rows','protected'}
 }
 def numeric(name,keys):
  assert set(keys)<=allowed[name]
  p=Path(inputs[name]['path']);assert sha(p)==inputs[name]['sha256']
  with np.load(p,allow_pickle=False) as z:
   out={k:z[k] for k in keys}
  events.append(dict(path=str(p),members=keys));return out
 verified={}
 for name in ['WT','P1_checkpoint','P1_representation','WT_cache','WT_carrier_identity','P3_panel','cached_official_index','official_local_checker']:
  p=Path(inputs[name]['path']);actual=sha(p);assert actual==inputs[name]['sha256'],(name,actual)
  verified[name]=dict(path=str(p),sha256=actual,bytes=p.stat().st_size,numeric_read=name in allowed or name=='WT')
 panel=Path(inputs['P3_panel']['path']).read_text().splitlines();assert len(panel)==500 and len(set(panel))==500
 contractpath=OLD/'data_manifest/P3_CURRENT_PUBLIC_CONTRACT.json';contract=json.loads(contractpath.read_text())
 index=json.loads(Path(inputs['cached_official_index']['path']).read_text())['T3:bcatenin']
 assert contract['board']=='T3:bcatenin' and contract['n_genes']==index['n_genes']==500
 assert contract['min_cells']==index['min_cells'] and contract['max_cells']==index['max_cells']
 carrier=numeric('WT_carrier_identity',['x','coords','genes','carrier_rows','protected'])
 assert np.array_equal(carrier['genes'],np.array(panel))
 # Independently verify carrier expressions/coordinates against official WT.
 wt=ad.read_h5ad(inputs['WT']['path'],backed='r')
 try:
  rows=carrier['carrier_rows'];order=np.argsort(rows);gix=wt.var_names.get_indexer(panel);assert (gix>=0).all()
  block=wt.X[rows[order],:]
  if sparse.issparse(block):block=block.toarray()
  wx=np.asarray(block[:,gix],dtype=np.float32)[np.argsort(order)]
  coords=np.asarray(wt.obsm['spatial_3D'][rows],dtype=np.float32)
 finally:wt.file.close()
 assert np.array_equal(wx,carrier['x']) and np.array_equal(coords,carrier['coords'])
 cache=numeric('WT_cache',['wt_logits','wt_value','gate','eps']);ck=numeric('P1_checkpoint',['log_sd'])
 sd=np.exp(np.clip(ck['log_sd'][0],-2,1.5))
 lg=np.clip(cache['wt_logits'].astype(np.float32),-14,14).astype(np.float32)
 mu=np.clip(cache['wt_value'].astype(np.float32),.05,12).astype(np.float32)
 pred=((cache['gate']<1/(1+np.exp(-lg)))*np.clip(mu+sd*cache['eps'],.01,12)).astype(np.float32)
 pred[:,carrier['protected']]=wx[:,carrier['protected']]
 original=OLD/'predictions/B1_V330_WT_decoder_P3_Ctnnb1.h5ad';assert sha(original)==EXPECTED
 checkerpath=Path(inputs['official_local_checker']['path'])
 spec=importlib.util.spec_from_file_location('frozen_format_only_safe',checkerpath);checker=importlib.util.module_from_spec(spec);spec.loader.exec_module(checker)
 x,cc,ct,a=checker._prediction(original,panel,need_coords=True,allow_reorder=False)
 checks=dict(original_sha_exact=sha(original)==EXPECTED,expression_bitwise_equal=np.array_equal(x,pred),coordinates_bitwise_equal=np.array_equal(cc,coords),
  exact_gene_order=list(a.var_names)==panel,shape=list(a.shape)==[3000,500],float32=str(a.X.dtype)=='float32',
  finite=bool(np.isfinite(x).all()),nonnegative=bool((x>=0).all()),spatial_3D_exact_shape=list(a.obsm['spatial_3D'].shape)==[3000,3],
  coords_finite=bool(np.isfinite(cc).all()),official_WT_carrier_exact=True,
  cell_count_allowed=contract['min_cells']<=len(x)<=contract['max_cells'],file_size_allowed=original.stat().st_size<=contract['max_file_bytes'])
 assert all(checks.values()),checks
 rebuild=OUT/'B1_WT_CACHE_RECONSTRUCTED.npz'
 np.savez_compressed(rebuild,X=pred,spatial_3D=coords,genes=np.array(panel),carrier_rows=rows,protected=carrier['protected'])
 fresh=np.load(rebuild,allow_pickle=False);assert np.array_equal(fresh['X'],x) and np.array_equal(fresh['spatial_3D'],cc)
 destination=ROOT/'predictions/FINAL_SAFE_CANDIDATE.h5ad';destination.parent.mkdir(exist_ok=True)
 if destination.exists():assert sha(destination)==EXPECTED
 else:
  # Open exclusive destination: no accidental overwrite of any frozen candidate.
  with original.open('rb') as src,destination.open('xb') as dst:shutil.copyfileobj(src,dst,4<<20)
 assert sha(destination)==sha(original)==EXPECTED
 xx,ccc,_,aa=checker._prediction(destination,panel,need_coords=True,allow_reorder=False)
 assert np.array_equal(xx,x) and np.array_equal(ccc,cc) and aa.obs.equals(a.obs) and aa.var.equals(a.var)
 # Preserve actual source status; current checkout is NOT inferred training commit.
 repo=HOME/'arginine/ctrltrans';sourcepaths=['scripts/research_v328_p1_trainable_generator.py','scripts/research_v329_p1_to_p2.py','scripts/research_v330_neural_ot.py']
 sources=[]
 for rel in sourcepaths:
  p=repo/rel
  sources.append(dict(path=str(p),sha256=sha(p) if p.exists() else None,git_tracked=git(repo,['ls-files','--error-unmatch',rel])['returncode']==0,current_status=git(repo,['status','--short','--untracked-files=normal','--',rel])['stdout']))
 oldcode=OLD/'src/p3_baselines.py';oldcodehash=sha(oldcode);assert oldcodehash==fr['code_sha256']
 provenance=dict(status='FILE_READY_FORMAT_VALIDATED',file=dict(path=str(destination),sha256=EXPECTED,bytes=destination.stat().st_size,copy_mode='Exact source binary; metadata not rewritten',original=str(original)),
  target=fr['protocol']['target'],board=fr['protocol']['board'],stage=fr['protocol']['stage'],seed=fr['protocol']['seed'],gate_epsilon_seed=fr['protocol']['gate_epsilon_seed'],
  generation=dict(model='Frozen V330 WT decoder raw',response='ZERO_NO_TARGET_RESPONSE',new_parameters_fitted=0,
    command=f'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python {ROOT}/src/rebuild_safe.py',
    actual_reconstruction='WT-cache wt_logits/wt_value/gate/eps plus checkpoint log_sd and frozen official WT carrier protected values',
    scope_limit='Cache replay verified bitwise; NOT bare-checkpoint end-to-end reconstruction of encoder/decoder/carrier selection.',
    historical_generation_code=dict(path=str(oldcode),sha256=oldcodehash,frozen_hash_matches=True)),
  format=dict(status='FORMAT_VALIDATED',checks=checks,loader=str(checkerpath),loader_sha256=sha(checkerpath),loader_function='_prediction',need_coords=True,allow_reorder=False,task_metric_calls=0,
    frozen_contract=dict(path=str(contractpath),sha256=sha(contractpath),min_cells=contract['min_cells'],max_cells=contract['max_cells'],n_genes=500,max_file_bytes=contract['max_file_bytes']),
    contract_freshness='Frozen2026-11-19 public contract rechecked locally; no claim of current online contract refresh'),
  reconstruction=dict(path=str(rebuild),sha256=sha(rebuild),expression_exact=True,coordinates_exact=True,numeric_accessed_members=events),
  input_records=verified,source_code=sources,
  commits=dict(ctrltrans_current_HEAD=git(repo,['rev-parse','HEAD']),historical_checkpoint_training_commit='UNKNOWN_NOT_INFERRED_FROM_CURRENT_HEAD',
    original_P3_package_current_HEAD=git(OLD,['rev-parse','HEAD']),official_scorer_frozen_commit=fr['protocol']['scorer_commit'],
    rebuild_code_sha256=sha(__file__),original_generation_manifest_sha256=sha(frozenpath)),
  eligibility=dict(recorded_source_eligibility=fr['protocol']['source_eligibility'],frozen_source_lineage='VERIFIED_INPUT_SHA_AND_WT_CACHE_MEMBERS',
    official_training_use_permission='RECORDED_OFFICIAL_P1_AND_E8.75_WT_SCOPE; NO_NEW_EXTERNAL_RESPONSE',
    current_competition_eligibility_confirmation='UNKNOWN_TEAM_OR_OFFICIAL_CONFIRMATION_REQUIRED',historical_row_selection=fr['row_selection'],
    training_full_lineage_rerun=False,protected_Ctnnb1_response_read=False,cached_parent_KO_or_response_members_read=False),
  approval_states=dict(FILE_READY=True,FORMAT_VALIDATED=True,ELIGIBILITY_CONFIRMED='UNKNOWN_TEAM_OR_OFFICIAL_CONFIRMATION',
    TEAM_APPROVED='UNKNOWN_FOR_THIS_EXACT_SHA',OFFICIALLY_ACCEPTED=False,official_server_receipt=None,team_opt_in='UNKNOWN',remaining_submissions='UNKNOWN'),
  actions=dict(upload=False,opt_in=False,competition_API_calls=0,submissions=0,B1_modified=False),
  runtime=dict(seconds=time.monotonic()-start,cpu_only=True),timestamp=datetime.datetime.now().astimezone().isoformat())
 put(ROOT/'FINAL_SAFE_CANDIDATE.json',provenance)
 put(OUT/'REBUILD_SAFE_AUDIT.json',dict(status='PASS',checks=checks,copy_sha256=sha(destination),original_unchanged=sha(original)==EXPECTED,rebuild_sha256=sha(rebuild),provenance_sha256=sha(ROOT/'FINAL_SAFE_CANDIDATE.json'),numeric_accessed_members=events,code_sha256=sha(__file__),no_parent_response_members=True,no_hidden_truth=True))
 (OUT/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='SHA256SUMS'))
 print(json.dumps(dict(status='SUCCESS_SAFE_CANDIDATE_READY',path=str(destination),sha256=sha(destination),all_checks=checks,provenance_sha256=sha(ROOT/'FINAL_SAFE_CANDIDATE.json'),seconds=time.monotonic()-start),indent=2),flush=True)
if __name__=='__main__':main()
