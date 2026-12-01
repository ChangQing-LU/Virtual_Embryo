"""One final WT-only emission experiment; no P2/KO payload or target response.

Original V330 positive law clips a Gaussian, creating boundary point masses.
Test a genuinely truncated Gaussian with one train-only global scale. This
changes the observation law, not a perturbation response, mean adapter,
copula, target descriptor or neural capacity. Fail the fixed gate -> stop.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,datetime,hashlib,json,time,resource,csv
from pathlib import Path
import numpy as np
from scipy.special import expit,ndtr,ndtri
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist
ROOT=Path(__file__).resolve().parents[1];HOME=ROOT.parents[1]
BASE=HOME/'arginine/ctrltrans/runs/research_v328_p1_trainable_generator_20261118'
TRANSFER=HOME/'arginine/ctrltrans/runs/research_v329_p1_to_p2_20261118'
PROTO=ROOT/'configs/LAST_EXPERIMENT_FROZEN.json'
ACCESS=[]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def load(p,keys):
 # Explicit archive members: never materialize KO_x, ko_logits or parent.
 with np.load(p,allow_pickle=False) as z:d={k:z[k] for k in keys}
 ACCESS.append(dict(path=str(p),members=keys))
 return d
def dump(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def select(ids,n,salt):
 order=sorted(range(len(ids)),key=lambda i:hashlib.sha256((salt+':'+str(ids[i])).encode()).digest())
 return np.asarray(order[:min(n,len(order))])
def rows(seed):
 return dict(checkpoint=BASE/f'seed{seed}/checkpoint_6000.npz',representation=BASE/f'seed{seed}/representation.npz',
  wtcache=TRANSFER/f'seed{seed}_inference.npz',carrier=TRANSFER/'query_carrier.npz',
  train=BASE/'train.npz',validation=BASE/'validation.npz')
CKKEY=['log_sd','bias','base_logit','base_pos','gene_scale','state.weight','condition.weight']+[f'{a}.{i}.{b}' for a in ['encoder','decoder'] for i in [0,2,4] for b in ['weight','bias']]
def forward(x,m,r):
 z=(x[:,r['allowed']]-r['pca_mean'])@r['pca_components'].T
 states=cdist(z,r['centers'],'sqeuclidean').argmin(1)
 cond=np.column_stack([m['state.weight'][states],np.broadcast_to(m['condition.weight'][0],(len(x),8))])
 h=np.column_stack([x/m['gene_scale'],cond]).astype(np.float32)
 for i in [0,2,4]:
  h=h@m[f'encoder.{i}.weight'].T+m[f'encoder.{i}.bias']
  if i!=4:h=h*expit(h)
 latent=h[:,:16]
 h=np.column_stack([latent,cond])
 for i in [0,2,4]:
  h=h@m[f'decoder.{i}.weight'].T+m[f'decoder.{i}.bias']
  if i!=4:h=h*expit(h)
 h=h+m['bias'][0];lg=np.clip(m['base_logit'][states]+h[:,:500],-14,14);v=np.clip(m['base_pos'][states]+h[:,500:],.05,12)
 return lg.astype(np.float32),v.astype(np.float32),np.exp(np.clip(m['log_sd'][0],-2,1.5)),states
def freeze():
 assert not PROTO.exists()
 files={}
 for s in [3281811,3281812]:
  for key,p in rows(s).items():files[str(p)]=dict(sha256=sha(p),role=key)
 cfg=dict(route='WT-only censor-aware positive emission; bounded truncated Gaussian vs clipped Gaussian',
  frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),code_sha256=sha(__file__),inputs=files,
  seeds=[3281811,3281812],fit_cells=2048,validation_cells=512,stage_query_cells=768,
  quantile_nodes=64,positive_lower=.01,positive_upper=12.,scale_bounds=[.25,4.],
  estimator='One global positive residual scale per frozen teacher, truncated Gaussian maximum likelihood on P1 WT train only',
  primary='cell-conditional full-hurdle quantile CRPS, lower better; WT reconstruction proxy, NOT DES/DCS or unseen-target validation',
  arms=['B1_clipped','main_truncated','ablation_same_scale_clipped','negative_gene_permuted_sigma','train_state_empirical'],
  gate=dict(required_primary_relative_gain=.01,all_seeds_and_domains=True,mean_bias_MSE_ratio_max=1.02,
    must_beat_train_state_empirical=True,must_beat_ablation=True,distribution_mean_not_target_response=True),
  calibration_after_held_evaluation=False,no_P2_or_KO_members=True,no_candidate_if_source_gate_fails=True,
  boundaries=['P1 source WT validation historically consumed/checkpoint selection; not pristine blinded replication',
   'E8.75 query WT reconstruction conditions on observed WT input; not Ctnnb1 biology or cell-state causal response',
   'Source train normalization and representation inherited; no new normalization or state identification',
   'If target-agnostic shape wins WT gate, P3 content and team approval still separate'])
 dump(PROTO,cfg);print('FROZEN',sha(PROTO),flush=True)
def fit():
 cfg=json.loads(PROTO.read_text());assert sha(__file__)==cfg['code_sha256']
 for p,d in cfg['inputs'].items():assert sha(p)==d['sha256']
 train=load(BASE/'train.npz',['WT_x','WT_rows','genes']);ix=select(train['WT_rows'],cfg['fit_cells'],'FINAL_CENSOR_FIT');x=train['WT_x'][ix]
 allowed=~np.isin(train['genes'],['Gata4','Gata5','Gata6','Mab21l2','Ctnnb1'])
 records=[]
 for seed in cfg['seeds']:
  files=rows(seed);m=load(files['checkpoint'],CKKEY);r=load(files['representation'],['allowed','pca_mean','pca_components','centers'])
  lg,v,sd,states=forward(x,m,r);mask=(x>0)&np.broadcast_to(allowed,x.shape);yy=x[mask];mu=v[mask];ss=np.broadcast_to(sd,x.shape)[mask]
  assert yy.min()>=.01 and yy.max()<=12,(yy.min(),yy.max())
  def objective(tau):
   sig=ss*tau;a=(.01-mu)/sig;b=(12-mu)/sig
   return float(np.mean(np.log(sig)+.5*((yy-mu)/sig)**2+.5*np.log(2*np.pi)+np.log(np.maximum(ndtr(b)-ndtr(a),1e-14))))
  opt=minimize_scalar(objective,bounds=cfg['scale_bounds'],method='bounded',options=dict(xatol=1e-5,maxiter=60));assert opt.success
  p=ROOT/'checkpoints'/f'last_emission_seed{seed}.npz';assert not p.exists()
  # Store whole-cell train observations only WT for empirical strong baseline.
  with p.open('xb') as f:np.savez_compressed(f,tau=np.array(opt.x),sd=sd,train_WT=x,train_states=states,train_original_rows=train['WT_rows'][ix],genes=train['genes'],allowed=allowed,protocol_sha256=np.array(sha(PROTO)))
  records.append(dict(seed=seed,path=str(p),sha256=sha(p),tau=float(opt.x),objective=float(opt.fun),optimizer_evaluations=int(opt.nfev),positive_training_observations=int(mask.sum())))
 dump(ROOT/'diagnostics/LAST_FIT_FROZEN.json',dict(protocol_sha256=sha(PROTO),records=records,numeric_access=ACCESS,held_WT_opened=False,code_sha256=sha(__file__)))
 print('FIT',json.dumps(records),flush=True)
def forecast_quantiles(lg,v,sd,tau,arm,u):
 p=expit(lg.astype(float))
 z=(u[None,None,:]-(1-p[:,:,None]))/np.maximum(p[:,:,None],1e-12)
 z=np.clip(z,1e-10,1-1e-10);sigma=sd[None,:,None]*tau
 if arm=='negative_gene_permuted_sigma':
  # Prespecified identity-hash permutation, no labels or seed search.
  order=sorted(range(len(sd)),key=lambda i:hashlib.sha256(('sigma_null:'+str(i)).encode()).digest())
  sigma=sd[np.asarray(order)][None,:,None]*tau
 if arm in ['main_truncated','negative_gene_permuted_sigma']:
  a=ndtr((.01-v[:,:,None])/sigma);b=ndtr((12-v[:,:,None])/sigma)
  q=v[:,:,None]+sigma*ndtri(np.clip(a+(b-a)*z,1e-12,1-1e-12))
 else:q=np.clip(v[:,:,None]+sigma*ndtri(z),.01,12)
 return np.where(u[None,None,:]>(1-p[:,:,None]),q,0.)
def assess(x,lg,v,sd,state,model,arm,nodes=64):
 u=(np.arange(nodes)+.5)/nodes;S=0.;N=0;means=[];dets=[]
 if arm=='train_state_empirical':
  tr=model['train_WT'];ts=model['train_states'];tab={}
  for st in np.unique(state):
   a=tr[ts==st]
   if len(a)<16:a=tr
   tab[int(st)]=np.quantile(a,u,axis=0).T
 for lo in range(0,len(x),32):
  yy=x[lo:lo+32];mask=model['allowed'];n=len(yy)
  if arm=='train_state_empirical':q=np.array([tab[int(s)] for s in state[lo:lo+n]])
  else:q=forecast_quantiles(lg[lo:lo+n],v[lo:lo+n],sd,1. if arm=='B1_clipped' else float(model['tau']),arm,u)
  diff=yy[:,:,None]-q
  loss=2*np.mean(np.where(diff>=0,u[None,None,:]*diff,(u[None,None,:]-1)*diff),axis=2)
  S+=float(loss[:,mask].sum());N+=int(n*mask.sum());means.append(q.mean(2));dets.append((q>0).mean(2))
 means=np.concatenate(means);dets=np.concatenate(dets);mask=model['allowed']
 return dict(hurdle_CRPS=S/N,marginal_mean_MSE=float(np.mean((means[:,mask].mean(0)-x[:,mask].mean(0))**2)),
  detection_MSE=float(np.mean((dets[:,mask].mean(0)-(x[:,mask]>0).mean(0))**2)),
  boundary_lower_expected=float(np.mean((means[:,mask]<.011))),cells=len(x),genes=int(mask.sum()))
def evaluate():
 cfg=json.loads(PROTO.read_text());fr=json.loads((ROOT/'diagnostics/LAST_FIT_FROZEN.json').read_text())
 assert sha(__file__)==cfg['code_sha256'];marker=ROOT/'diagnostics/LAST_EVALUATION_OPENED.json';assert not marker.exists()
 dump(marker,dict(fit_manifest_sha256=sha(ROOT/'diagnostics/LAST_FIT_FROZEN.json'),time=time.time(),freeze_before_held=True))
 val=load(BASE/'validation.npz',['WT_x','WT_rows','genes']);iv=select(val['WT_rows'],cfg['validation_cells'],'FINAL_CENSOR_VALIDATION')
 carrier=load(TRANSFER/'query_carrier.npz',['x','genes','carrier_rows']);iq=select(carrier['carrier_rows'],cfg['stage_query_cells'],'FINAL_CENSOR_STAGE_QUERY')
 results=[]
 for rec in fr['records']:
  seed=rec['seed'];assert sha(rec['path'])==rec['sha256'];model=load(rec['path'],['tau','sd','train_WT','train_states','allowed'])
  m=load(rows(seed)['checkpoint'],CKKEY);r=load(rows(seed)['representation'],['allowed','pca_mean','pca_components','centers'])
  for domain,x in [('P1_WT_validation',val['WT_x'][iv]),('E8.75_official_WT_query',carrier['x'][iq])]:
   lg,v,sd,state=forward(x,m,r)
   for arm in cfg['arms']:
    result=assess(x,lg,v,sd,state,model,arm,cfg['quantile_nodes'])
    results.append(dict(seed=seed,domain=domain,arm=arm,**result));print('METRIC',results[-1],flush=True)
 fields=list(results[0])
 with (ROOT/'LAST_EXPERIMENT_RESULTS.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(results)
 lookup={(r['seed'],r['domain'],r['arm']):r for r in results};criteria={}
 for seed in cfg['seeds']:
  for domain in ['P1_WT_validation','E8.75_official_WT_query']:
   main=lookup[seed,domain,'main_truncated'];base=lookup[seed,domain,'B1_clipped'];emp=lookup[seed,domain,'train_state_empirical'];abl=lookup[seed,domain,'ablation_same_scale_clipped']
   prefix=str(seed)+'_'+domain
   criteria[prefix+'_CRPS_vs_B1']=main['hurdle_CRPS']<=.99*base['hurdle_CRPS']
   criteria[prefix+'_CRPS_vs_empirical']=main['hurdle_CRPS']<emp['hurdle_CRPS']
   criteria[prefix+'_CRPS_vs_ablation']=main['hurdle_CRPS']<abl['hurdle_CRPS']
   criteria[prefix+'_mean_no_damage']=main['marginal_mean_MSE']<=1.02*base['marginal_mean_MSE']
 passed=all(criteria.values())
 dump(ROOT/'diagnostics/LAST_EXPERIMENT_GATE.json',dict(status='WT_SOURCE_GATE_PASS' if passed else 'NO_GO_RETAIN_SAFE_B1',criteria=criteria,
  candidate_H5AD='NOT_CREATED_SOURCE_GATE_FAILED' if not passed else 'PENDING_INDEPENDENT_REVIEW',
  TRANSFER='TRANSFER_NOT_ESTABLISHED',state_causal_supervision=False,nonzero_target_response=False,
  DES_DCS_PSS_MMD_CSS='NOT_RUN_SOURCE_GATE_FAILURE' if not passed else 'NOT_RUN_PENDING_REVIEW',
  numeric_access=ACCESS,no_after_evaluation_fit=True))
 print('GATE',passed,flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('step',choices=['freeze','fit','evaluate']);a=ap.parse_args()
 start=time.time();{'freeze':freeze,'fit':fit,'evaluate':evaluate}[a.step]()
 dump(ROOT/'logs'/('last_'+a.step+'_resources.json'),dict(seconds=time.time()-start,maxrss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,threads=1,gpu=False))
if __name__=='__main__':main()
