import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import core
from evaluate_suite import score_packet
for donor in (1,2):
 for name in ('FROZEN_FULL','H2_D3_COVARIANCE_ONLY'):
  score_packet(core.ROOT/'experiments/D_distribution/stability'/f'donor{donor}'/(name+'.npz'),'H2',('S1','S2'),'legacy',f'stability_donor{donor}')
