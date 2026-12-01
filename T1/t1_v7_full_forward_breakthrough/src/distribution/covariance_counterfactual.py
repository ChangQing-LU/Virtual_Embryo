"""Single predeclared D3: remove mean drift, retain frozen D2 covariance fit."""
import sys,json,copy,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import core
import numpy as np
from distribution.transport import generate
R=core.ROOT;out=R/'experiments/D_distribution'
protocol=R/'configs/D3_COVARIANCE_ONLY_PROTOCOL.json'
if not protocol.exists():core.json_out(protocol,dict(status='FROZEN_BEFORE_D3_EVALUATION',iteration=2,window='H2',hypothesis='Lagged mean drift may damage signed DE even when covariance transport helps distribution shape',fit='Reuse untouched H2_FULL_SOURCE_FIT; do not refit or change regularization',one_change='Every conditional group drift vector set to exact zero',unchanged=['features','rank8 basis','variance ratios','SPD transport','fine-state quota','source anchors','seed','CP10K and zero-support projection'],controls=['FROZEN_FULL','H2_D1_DIAGONAL','H2_D2_LOWRANK'],target_reads_in_generation=False,promotion='development counterfactual only; independent study/cross-window evidence still required'))
with core.numeric_lock():
 meta=json.loads((out/'H2_FULL_SOURCE_FIT.json').read_text());a=core.arrays(out/'H2_FULL_SOURCE_FIT.npz');model={k:v for k,v in meta.items() if k!='groups'}
 for k in ('features','basis','center','scale','training_rows'):model[k]=a[k]
 model['groups']={}
 for name,gmeta in meta['groups'].items():
  g=dict(gmeta);prefix=f'g{gmeta["index"]}_'
  for k,v in a.items():
   if k.startswith(prefix):g[k[len(prefix):]]=v
  assert 'drift' in g;g['drift']=np.zeros_like(g['drift']);model['groups'][name]=g
 U=core.unit('H2');rows=core.canonical(U['rows_F'],U['ids']);ids=np.asarray(U['ids'])[rows].astype(str);labels=np.asarray(U['raw_labels'])[rows].astype(str)
 p,trace=generate('H2',dict(x=U['x'][rows],labels=labels),seed=0,variant='D2',model=model);checks=core.integrity(p,ids)
 original=U['x'][rows].toarray().astype('f4');trace.update(counterfactual='DRIFT_ZERO_ONLY',state_mean_shift_L2=float(np.linalg.norm(p.mean(0)-original.mean(0))),changed_elements=int(np.count_nonzero(p!=original)),CP10K_integrity=checks,original_checkpoint_SHA=core.sha(out/'H2_FULL_SOURCE_FIT.npz'),model_json_SHA=core.sha(out/'H2_FULL_SOURCE_FIT.json'),code_SHA=core.sha(__file__),protocol_SHA=core.sha(protocol),target_used=False)
path=out/'H2_D3_COVARIANCE_ONLY.npz';core.npz_out(path,prediction=p,rows=rows,ids=ids,labels=labels)
core.json_out(out/'H2_D3_COVARIANCE_ONLY_TRACE.json',trace)
core.json_out(path.with_suffix('.seal.json'),dict(status='SEALED_READY_FOR_MAIN',sha256=core.sha(path),window='H2',variant='D3_COVARIANCE_ONLY',target_used=False,trace_SHA=core.sha(out/'H2_D3_COVARIANCE_ONLY_TRACE.json')))
print(json.dumps(dict(status='SEALED',path=str(path),checks=checks,changed_elements=trace['changed_elements'])),flush=True)
