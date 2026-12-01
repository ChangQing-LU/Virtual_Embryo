"""Confidence-conserving source-only A2 realization and exact control repair."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import core
import numpy as np
from evaluate_suite import save_rows
R=core.ROOT
protocol=R/'configs/A2_REALIZATION_PROTOCOL.json'
if not protocol.exists():core.json_out(protocol,dict(frozen_before_A2_scores=True,version=2,reason='Within-state direction standardization must not amplify empirical-Bayes confidence shrinkage',base_strength=.15,amplitude='min(1,norm(EB delta)/norm(frozen pooled_ridge delta))',quotas='unchanged frozen FULL',state_pooling='population gene direction; no invented mapping from marker-lineage states to fine states',target_used=False,comparison='FROZEN_FULL, TOPK_W, A_pooled_ridge, ZERO; all historical',promotion='No promotion if uncertainty gate returns ZERO; do not manufacture difference'))
paths=[];audit=[]
for w in ('H2','H1','H3'):
 with core.numeric_lock():
  U=core.unit(w);p=R/'experiments/A_temporal/run_v2/packets'/w/'source_uncertainty_EB.npz';s=p.with_suffix('.seal.json')
  if p.exists() and s.exists():
   assert core.sha(p) in s.read_text();v=core.arrays(p);np.testing.assert_array_equal(v['genes'].astype(str),core.panel());d=np.where(v['feature_mask'],v['delta_gene'],0).astype(float)
   base=core.arrays(R/'experiments/A_temporal/run_v1/packets'/w/'pooled_ridge.npz')['delta_gene'].astype(float);ratio=min(1.,float(np.linalg.norm(d)/max(np.linalg.norm(base),1e-30)))
   align=np.asarray(U['x']@(d/max(np.linalg.norm(d),1e-30))).ravel();z=np.zeros(len(align))
   for state in range(len(U['names'])):
    ix=U['labels']==state;v0=align[ix];sd=np.std(v0);z[ix]=(v0-v0.mean())/sd if sd>1e-12 else 0.
   rows=core.topk(U,key=U['wf']*np.exp(.15*ratio*np.clip(z,-8,8)))
   paths.append(str(save_rows(U,w,'A2_source_uncertainty_EB',rows,dict(direction_packet=str(p),direction_SHA=core.sha(p),seal_SHA=core.sha(s),confidence_amplitude_ratio=ratio,effective_strength=.15*ratio,delta_norm=float(np.linalg.norm(d)),actual_replacements_vs_TOPK=len(set(rows)-set(core.topk(U))),target_used=False))))
  old=R/'experiments/selections'/w/'B_C_FULL.npz'
  if old.exists():
   with np.load(old,allow_pickle=False) as a:oldrows=a['rows']
   audit.append(dict(window=w,old_control='B_C_FULL',actual_semantics='FULL_QUOTA_TOPK',equals_TOPK=bool(np.array_equal(oldrows,core.topk(U))),equals_FROZEN_FULL=bool(np.array_equal(oldrows,core.canonical(U['rows_F'],U['ids']))),correction='Retain original artifact and receipts; use FROZEN_FULL for all primary comparisons; separate exact control below'))
   save_rows(U,w,'B_C_FULL_EXACT',U['rows_F'],dict(status='EXACT_FROZEN_CONTROL_NOT_NEW_MODEL',original_alias_preserved=True))
dest=R/'evidence/A2_REALIZATION_SEALED.json'
if not dest.exists():core.json_out(dest,dict(paths=paths,protocol_SHA=core.sha(protocol),target_used=False))
if audit and not (R/'evidence/B_CONTROL_IDENTITY_CORRECTION.csv').exists():core.table(R/'evidence/B_CONTROL_IDENTITY_CORRECTION.csv',audit)
print(json.dumps(dict(status='V2_REALIZED',paths=paths,audit=audit)),flush=True)
