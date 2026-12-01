"""H2 fixed 4x2 selector x conditional second-order calibration."""
from v8lib import *
def generate():
 with core.numeric_lock():
  U=core.unit('H2');m=load_h2();freeze_model(m,'H2_D3_REUSED')
  for name,legacy in [('FULL','FROZEN_FULL'),('TOPK','TOPK_W'),('TRI3','TRI3'),('ALPHA','ALPHA_L1')]:
   with np.load(V7/'experiments/selections/H2'/(legacy+'.npz'),allow_pickle=False) as z:rows=z['rows']
   rows=core.canonical(rows,U['ids']);x=U['x'][rows];ids=np.asarray(U['ids'])[rows].astype(str);labels=np.asarray(U['raw_labels'])[rows].astype(str);source=x.toarray().astype('f4')
   trace=dict(selector=legacy,selector_SHA=core.sha(V7/'experiments/selections/H2'/(legacy+'.npz')),source_SHA=U['binding']['sha256'],checkpoint=m['v8_input_SHA'],anchor_rows_SHA=digest(rows))
   packet('H2',name,source,rows,ids,trace)
   p,t=emit(m,x,labels);packet('H2',name+'_D3',p,rows,ids,dict(**trace,calibration=t));del p
  core.unit.cache_clear();gc.collect()
def evaluate():
 for name,alias in [('ALPHA','ALPHA_L1'),('ALPHA_D3',None),('TRI3','TRI3'),('TRI3_D3',None),('TOPK','TOPK_W'),('TOPK_D3',None),('FULL','FROZEN_FULL'),('FULL_D3','H2_D3_COVARIANCE_ONLY')]:
  score(R/'predictions/H2'/(name+'.npz'),'H2',alias)
if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['generate','score']);v=a.parse_args()
 generate() if v.mode=='generate' else evaluate()
