"""Sequential main-owned scoring of already sealed historical predictions."""
import sys,json,argparse,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import core
from evaluate_suite import score_packet
R=core.ROOT
def run(windows,splits,folder):
 failures=[]
 for w in windows:
  base=R/'experiments/selections'/w
  ps=[p for p in base.glob('*.npz') if not p.stem.startswith('TOPK_N')]
  priority={'FROZEN_FULL':0,'TOPK_W':1,'TRI3':2,'ALPHA_L1':3}
  ps=sorted(ps,key=lambda p:(priority.get(p.stem,4),p.stem))
  if w=='H2':
   ps=[p for p in ps if p.stem in priority]+sorted((R/'experiments/D_distribution').glob('H2_D*.npz'))+[p for p in ps if p.stem not in priority]
  for p in ps:
   if not p.with_suffix('.seal.json').exists():continue
   try:score_packet(p,w,tuple(splits),'legacy',folder)
   except Exception as e:
    item=dict(packet=str(p),window=w,status='EXECUTION_ERROR',error=repr(e),traceback=traceback.format_exc());failures.append(item);print(json.dumps(item),flush=True)
 if failures:
  dest=R/'logs'/(folder+'_failures.json')
  if not dest.exists():core.json_out(dest,failures)
 print('SUITE_PASS_COMPLETE',len(failures),'errors',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--windows',default='H2,H1,H3');p.add_argument('--splits',default='S1,S2');p.add_argument('--folder',default='suite_v1');a=p.parse_args();run(a.windows.split(','),a.splits.split(','),a.folder)
