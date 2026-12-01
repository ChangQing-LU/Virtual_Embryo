"""Main-only sealed historical evaluation. No training in this process."""
import sys,os,json,hashlib,argparse,time,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import core
import numpy as np
R=core.ROOT
def ah(a):
 a=np.ascontiguousarray(a);return hashlib.sha256(a.tobytes()).hexdigest()
def save_rows(U,w,name,rows,trace,folder='selections'):
 rows=core.canonical(rows,U['ids']);p=R/'experiments'/folder/w/(name+'.npz')
 if p.exists():return p
 ids=np.asarray(U['ids'])[rows].astype(str);q=np.bincount(U['labels'][rows],minlength=len(U['names']))
 assert len(rows)==len(np.unique(rows))==len(np.unique(ids))
 core.npz_out(p,rows=rows,ids=ids,quotas=q,names=np.asarray(U['names']))
 core.json_out(p.with_suffix('.seal.json'),dict(status='EXECUTED_SOURCE_ONLY_SELECTION',window=w,candidate=name,cutoff=core.WINDOWS[w]['origin'],target_used=False,NPZ_SHA256=core.sha(p),code_SHA256=core.sha(__file__),core_SHA256=core.sha(core.__file__),input_SHA256=U['input_hashes'],n=len(rows),unique_donors=len(set(ids)),row_SHA256=ah(rows),trace=trace))
 return p
def prepare_size():
 protocol=R/'configs/SIZE_SWEEP_PROTOCOL.json'
 if not protocol.exists():
  core.json_out(protocol,dict(version=1,freeze_before_scores=True,window='H2',counts=[1000,1500,2000,2500,3000,3500,4000,4500,5000,5118],donor_seed=0,split='S1',eval_seeds=[0,1,2],selector='within-state stable TOPK weights_F, source-ID canonicalized',quotas='capacity-constrained largest remainder of frozen FULL state mass',prediction_MMD_budget=1000,prediction_CSS_budget=1000,target_streams='frozen MMD2000 CSS1500 unchanged across N',reference='frozen FULL3000 separately; TOPK3000 for count-only comparison',promotion='exploration only; no N selected using historical scores can claim independent validation'))
 with core.numeric_lock():
  U=core.unit('H2');caps=np.bincount(U['labels'],minlength=len(U['names']));paths=[]
  for n in [1000,1500,2000,2500,3000,3500,4000,4500,5000,5118]:
   q=core.allocate(U['quotas'],caps,n);rows=core.topk(U,q);paths.append(str(save_rows(U,'H2',f'TOPK_N{n}',rows,dict(N=n,quotas=q.tolist(),quota_L1_drift=float(abs(q/n-U['quotas']/3000).sum())))))
  paths.append(str(save_rows(U,'H2','FROZEN_FULL',U['rows_F'],dict(mechanism='exact historical replay rows_F, untouched'))))
  seal=R/'experiments/selections/SIZE_ALL_SEALED.json'
  if not seal.exists():core.json_out(seal,dict(status='SEALED_BEFORE_EVALUATION',paths=paths,sha={p:core.sha(p) for p in paths},protocol_SHA=core.sha(protocol)))
 print('SIZE_SELECTIONS_SEALED',flush=True)
 return paths
def score_packet(packet,window,splits=('S1','S2'),budget='legacy',folder='suite_v1'):
 packet=Path(packet);name=packet.stem;seal=packet.with_suffix('.seal.json')
 if not seal.exists():raise RuntimeError(f'Prediction lacks pre-evaluation seal: {packet}')
 sealinfo=json.loads(seal.read_text());packet_sha=core.sha(packet)
 if packet_sha not in json.dumps(sealinfo):raise ValueError(f'Packet digest not bound in seal: {packet}')
 completed=R/'evidence'/folder/window/name
 expected=[completed/f'{split}_eval{seed}.json' for split in splits for seed in (0,1,2)]
 if all(f.exists() for f in expected):
  prior=[json.loads(f.read_text()) for f in expected]
  if all(o['packet_SHA']==packet_sha and o['score_protocol']==budget and o['evaluator_SHA']==core.sha(R/'src/evaluation/__init__.py') for o in prior):
   print('REUSED_COMPLETE_EXACT_RECEIPTS',window,name,flush=True);return
 with np.load(packet,allow_pickle=False) as archive:
  z={k:archive[k] for k in ('prediction','ids')} if 'prediction' in archive.files else {'rows':archive['rows']}
 donor=int(sealinfo.get('donor_seed',sealinfo.get('donor',0)))
 with core.numeric_lock():
  U=core.unit(window,donor)
  if 'prediction' in z:
   p=z['prediction'];ids=z['ids'].astype(str)
  else:
   rows=z['rows'].astype(int);ids=np.asarray(U['ids'])[rows].astype(str);p=U['x'][rows].toarray().astype('f4')
  order=np.argsort(ids,kind='stable');p=p[order];ids=ids[order];iv=core.integrity(p,ids);pred_sha=ah(p)
  from evaluation import load
  outdir=R/'evidence'/folder/window/name;outdir.mkdir(parents=True,exist_ok=True)
  if not (outdir/'PREDICTION_VALIDATION.json').exists():core.json_out(outdir/'PREDICTION_VALIDATION.json',dict(**iv,prediction_matrix_SHA=pred_sha,packet_SHA=core.sha(packet),seal_SHA=core.sha(seal),source_SHA=U['binding']['sha256'],target_used_in_prediction=False))
  for split in splits:
   kwargs=dict(mmd_budget=1000,css_budget=1000) if budget=='fixed1000' else {}
   scorer=load(window,split,**kwargs);projected=scorer.project(p)
   diag=outdir/f'{split}_DIRECTION.json'
   if not diag.exists():
    from scipy.stats import spearmanr
    from evaluation import CORE
    pm=CORE.pseudobulk(p);dp=pm-scorer.rm;dt=scorer.tm-scorer.rm;den=float(np.linalg.norm(dp)*np.linalg.norm(dt));active=np.abs(dt)>1e-8
    k=min(2000,len(dp));up=set(np.argsort(-dt)[:k]);dn=set(np.argsort(dt)[:k]);pu=set(np.argsort(-dp)[:k]);pd=set(np.argsort(dp)[:k])
    core.json_out(diag,dict(window=window,candidate=name,split=split,prediction_SHA=pred_sha,cosine_all_gene=float(dp@dt/den) if den else 0.,sign_accuracy=float((np.sign(dp[active])==np.sign(dt[active])).mean()),spearman=float(spearmanr(dp,dt).statistic),topK=k,up_hit_rate=len(up&pu)/k,down_hit_rate=len(dn&pd)/k,delta_l2=float(np.linalg.norm(dp)),truth_delta_l2=float(np.linalg.norm(dt)),delta_l2_error=float(np.linalg.norm(dp-dt)),target_reference_ID=scorer.meta.get('stats_verified_sha256'),use='historical evaluator-side diagnostic only; never training or candidate selection'))
   for seed in [0,1,2]:
    receipt=outdir/f'{split}_eval{seed}.json'
    if receipt.exists():continue
    start=time.time();cache=R/'evidence/score_cache'/window/f'{pred_sha}_{budget}_{split}_{seed}_{core.sha(R/"src/evaluation/__init__.py")[:12]}.json'
    reused=cache.exists()
    if reused:o=json.loads(cache.read_text())
    else:
     o=scorer.score(p,projected,seed);core.json_out(cache,o)
    raw=o['raw']
    result=dict(status='EXECUTED',window=window,origin=core.WINDOWS[window]['origin'],target=core.WINDOWS[window]['target'],candidate=name,donor_seed=donor,split=split,eval_seed=seed,N=len(p),score_protocol=budget,DES=raw['DES'],DCS=raw['DCS'],MMD2=raw['MMD'],CSS=raw['CSS'],MMD_components=o['MMD_components'],up_hits=o['up_hits'],down_hits=o['down_hits'],gene_pair_count=o['gene_pair_count'],prediction_SHA=pred_sha,packet_SHA=core.sha(packet),seal_SHA=core.sha(seal),evaluator_SHA=core.sha(R/'src/evaluation/__init__.py'),target_reference_ID=scorer.meta.get('stats_verified_sha256'),runtime_s=time.time()-start,independence='technical evaluation only; not biological replication')
    result['metric_cache_reused_identical_matrix']=reused
    core.json_out(receipt,result);print(json.dumps({k:result[k] for k in ['window','candidate','split','eval_seed','N','DES','DCS','MMD2','CSS','runtime_s']}),flush=True)
   del scorer,projected;gc.collect()
def main():
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['size','score']);a.add_argument('--packet');a.add_argument('--window',default='H2');a.add_argument('--splits',default='S1,S2');a.add_argument('--folder',default='suite_v1');a.add_argument('--budget',default='legacy');v=a.parse_args()
 if v.mode=='size':
  paths=prepare_size()
  for p in paths:score_packet(p,'H2',('S1',),'fixed1000','size_sweep_v1')
 else:score_packet(v.packet,v.window,tuple(v.splits.split(',')),v.budget,v.folder)
if __name__=='__main__':main()
