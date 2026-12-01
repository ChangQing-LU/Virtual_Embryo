"""Execute exact algorithm at earliest origin; no future-stage covariance."""
from v8lib import *
def generate(window):
 with core.numeric_lock():
  U=core.unit(window);m=fresh(window);assert m['past'] is None
  evidence=[]
  selectors=[('FULL','FROZEN_FULL'),('TOPK','TOPK_W')]+([('B1','B_B1_TIE_RANK')] if window=='H3' else [])
  for name,legacy in selectors:
   with np.load(V7/'experiments/selections'/window/(legacy+'.npz'),allow_pickle=False) as z:rows=z['rows']
   rows=core.canonical(rows,U['ids']);x=U['x'][rows];ids=np.asarray(U['ids'])[rows].astype(str);labels=np.asarray(U['raw_labels'])[rows].astype(str);base=x.toarray().astype('f4')
   trace=dict(selector=legacy,selector_SHA=core.sha(V7/'experiments/selections'/window/(legacy+'.npz')),source_SHA=U['binding']['sha256'],temporal_support=False,reason='No official earlier stage at8.5; exact conditional past=None gives ratio1 and transportI',scope='DEV')
   packet(window,name,base,rows,ids,trace)
   p,t=emit(m,x,labels);packet(window,name+'_D3',p,rows,ids,dict(**trace,calibration=t))
   # Same selected rows; only exact CP10K panel-mass restoration, no D3.
   f=m['features'];ctrl=base.copy()
   for lo in range(0,len(base),128):
    a=base[lo:lo+128].astype(float);lin=np.expm1(a[:,f]);mass=10000-(np.expm1(a).sum(1)-lin.sum(1));ctrl[lo:lo+128,f]=np.log1p(lin*(mass/np.maximum(lin.sum(1),1e-30))[:,None]).astype('f4')
   packet(window,name+'_CLOSURE_CONTROL',ctrl,rows,ids,dict(**trace,control='No variance/covariance transform; only selected-panel CP10K closure'))
   evidence.append(dict(window=window,selector=name,origin=8.5,horizon=core.WINDOWS[window]['target']-8.5,past=None,groups=len(m['groups']),nonzero_reliability_groups=sum(g['reliability']>0 for g in m['groups'].values()),sd_ratio_max_deviation=max(float(abs(g['ratio']-1).max()) for g in m['groups'].values()),transport_max_deviation=max(float(abs(g['transport']-np.eye(8)).max()) for g in m['groups'].values()),changed_elements=int(np.count_nonzero(p!=base)),mean_shift_L2=float(np.linalg.norm(p.mean(0)-base.mean(0))),maximum_change=float(abs(p-base).max()),D3_equals_closure=bool(np.array_equal(p,ctrl)),biological_prediction_support=False))
  core.table(R/'evidence'/(window+'_HORIZON_GENERATION.csv'),evidence)
  if window=='H3':
   import csv
   a=list(csv.DictReader((V7/'experiments/B_composition/sealed/H3/ALPHA_PARENTS.csv').open()));p=V7/'experiments/B_composition/sealed/H3/B1_TIE_RANK.json';v=json.loads(p.read_text())
   core.json_out(R/'evidence/B1_TIE_MECHANISM.json',dict(status='EXECUTED_REUSED_AUDIT',rows=a,nonzero_rank_multipliers=sum(float(z['rank_log_multiplier'])!=0 for z in a),supported_parents=sum(z['supported']=='True' for z in a),effective_alpha_tie_groups=len(set(float(z['alpha']) for z in a)),same_selected_rows_for_B1_and_B1_D3=True,quota_source='source composition plus withinparent source shares; rank neutral',frozen_packet_SHA=core.sha(p),actual_quotas=v['quotas'],warning='H3 B1 score signal is not evidence of predictive tie rank; all ranks neutral'))
def evaluate(window):
 for name,alias in [('FULL','FROZEN_FULL'),('TOPK','TOPK_W'),('B1','B_B1_TIE_RANK'),('FULL_D3',None),('TOPK_D3',None),('B1_D3',None),('FULL_CLOSURE_CONTROL',None),('TOPK_CLOSURE_CONTROL',None),('B1_CLOSURE_CONTROL',None)]:
  if window=='H1' and name.startswith('B1'):continue
  score(R/'predictions'/window/(name+'.npz'),window,alias)
if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['generate','score']);a.add_argument('--window',default='H3');v=a.parse_args()
 generate(v.window) if v.mode=='generate' else evaluate(v.window)
