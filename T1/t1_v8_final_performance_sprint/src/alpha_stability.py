"""Predeclared expansion after six matched ALPHA_D3 gains; technical only."""
from v8lib import *
def generate():
 for sp in ('S1','S2'):
  for seed in (0,1,2):
   p=json.loads((R/'evidence/receipts/H2/ALPHA_D3'/f'{sp}_eval{seed}.json').read_text());b=json.loads((R/'evidence/receipts/H2/ALPHA'/f'{sp}_eval{seed}.json').read_text())
   assert all((p[k]-b[k])*(1 if k in ('DES','DCS') else -1)>0 for k in ('DES','DCS','MMD2','CSS'))
 protocol=R/'configs/ALPHA_TECHNICAL_STABILITY.json'
 if not protocol.exists():core.json_out(protocol,dict(status='FROZEN_BEFORE_EXTRA_SEED_SCORES',condition='ALPHA_D3 donor0 beats matched ALPHA in all6 units/all4metrics',donor_seeds=[1,2],split=['S1','S2'],eval_seeds=[0,1,2],fixed_model='H2 original V7 full-source conditional covariance, zero drift',selector='frozen ALPHA quota + donor-specific frozen FULL C1 weights TOPK',independence='technical emit/selector seed, not animals/studies',parameters_changed=False))
 audits=[]
 for donor in (1,2):
  with core.numeric_lock():
   U=core.unit('H2',donor);m=load_h2()
   with np.load(V7/'experiments/selections/H2/ALPHA_L1.npz',allow_pickle=False) as ar:q=ar['quotas']
   rows=core.topk(U,q);ids=np.asarray(U['ids'])[rows].astype(str);labels=np.asarray(U['raw_labels'])[rows].astype(str);x=U['x'][rows];base=x.toarray().astype('f4')
   trace=dict(donor_seed=donor,quotas=q.tolist(),weights_SHA=digest(U['wf']),source_SHA=U['binding']['sha256'],selector='same frozenALPHA quota, donor-specific FULLC1 stable topk',protocol_SHA=core.sha(protocol),input_hashes=U['input_hashes'])
   packet('H2',f'ALPHA_DONOR{donor}',base,rows,ids,trace,donor)
   p,tr=emit(m,x,labels);packet('H2',f'ALPHA_D3_DONOR{donor}',p,rows,ids,dict(**trace,calibration=tr),donor)
   with np.load(R/'predictions/H2/ALPHA.npz',allow_pickle=False) as z:oldrows=z['rows']
   audits.append(dict(donor_seed=donor,overlap_with_donor0=len(set(rows)&set(oldrows)),equal_row_set_to_donor0=bool(set(rows)==set(oldrows)),baseline_matrix_SHA=digest(base),D3_matrix_SHA=digest(p),biological_independent_unit=False))
 core.table(R/'evidence/ALPHA_SELECTION_SEED_AUDIT.csv',audits)
def evaluate():
 for donor in (1,2):
  for name in (f'ALPHA_DONOR{donor}',f'ALPHA_D3_DONOR{donor}'):score(R/'predictions/H2'/(name+'.npz'),'H2',donor=donor)
if __name__=='__main__':
 import sys
 {'generate':generate,'score':evaluate}[sys.argv[1]]()
