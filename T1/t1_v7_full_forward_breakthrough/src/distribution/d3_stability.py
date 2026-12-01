"""Frozen covariance-only technical donor stability; no future reads."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import core
import numpy as np
from distribution.transport import generate
R=core.ROOT;D=R/'experiments/D_distribution'
protocol=R/'configs/D3_STABILITY_PROTOCOL.json'
if not protocol.exists():core.json_out(protocol,dict(frozen_before_additional_seed_scores=True,window='H2',donor_seeds=[0,1,2],splits=['S1','S2'],eval_seeds=[0,1,2],model='D3 covariance-only; freeze donor0 full-source fit, zero drift',baseline='exact corresponding donor-seed historical FULL rows',effect='technical donor-selection stability only, not three independent animals',selection='all predefined seeds; no seed selection or model retuning'))
for donor in (1,2):
 with core.numeric_lock():
  meta=json.loads((D/'H2_FULL_SOURCE_FIT.json').read_text());a=core.arrays(D/'H2_FULL_SOURCE_FIT.npz');m={k:v for k,v in meta.items() if k!='groups'};m.update({k:a[k] for k in ('features','basis','center','scale','training_rows')});m['groups']={}
  for key,gm in meta['groups'].items():
   g=dict(gm);prefix=f'g{gm["index"]}_';g.update({k[len(prefix):]:v for k,v in a.items() if k.startswith(prefix)});g['drift']=np.zeros_like(g['drift']);m['groups'][key]=g
  U=core.unit('H2',donor);rows=core.canonical(U['rows_F'],U['ids']);ids=np.asarray(U['ids'])[rows].astype(str);labels=np.asarray(U['raw_labels'])[rows].astype(str);p,t=generate('H2',dict(x=U['x'][rows],labels=labels),seed=donor,variant='D2',model=m);checks=core.integrity(p,ids)
 folder=R/'experiments/D_distribution/stability'/f'donor{donor}';folder.mkdir(parents=True,exist_ok=True)
 for name,kw in [('FROZEN_FULL',dict(rows=rows,ids=ids)),('H2_D3_COVARIANCE_ONLY',dict(rows=rows,ids=ids,prediction=p,labels=labels))]:
  path=folder/(name+'.npz');core.npz_out(path,**kw);core.json_out(path.with_suffix('.seal.json'),dict(status='SEALED_SOURCE_ONLY_TECHNICAL_STABILITY',window='H2',donor_seed=donor,sha256=core.sha(path),code_SHA=core.sha(__file__),protocol_SHA=core.sha(protocol),checkpoint_SHA=core.sha(D/'H2_FULL_SOURCE_FIT.npz'),source_SHA=U['binding']['sha256'],input_hashes=U['input_hashes'],cutoff=9.5,target_used=False,checks=checks))
 print('STABILITY_SEALED',donor,flush=True)
