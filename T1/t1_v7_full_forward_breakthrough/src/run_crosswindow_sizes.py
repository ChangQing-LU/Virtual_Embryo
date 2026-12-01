"""Matched count-only historical development validation, all counts presealed."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import core
from evaluate_suite import score_packet
base=core.ROOT/'experiments/E_evaluator/crosswindow_size_20261120T055810_845041Z_294eb8'
order=['FROZEN_FULL','TOPK_N3000','TOPK_N1000','TOPK_N1500','TOPK_N2000','TOPK_N2500','TOPK_N3500','TOPK_N4000','TOPK_N4500','TOPK_N5000','TOPK_N5118']
for name in order:
 for window in ('H1','H3'):
  score_packet(base/window/(name+'.npz'),window,('S1',),'fixed1000','size_sweep_v1')
print('CROSSWINDOW_SIZE_COMPLETE',flush=True)
