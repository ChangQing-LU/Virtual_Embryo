"""Materialize the six-cell Pareto-positive H2 research candidate only."""
from v8lib import *

def main():
    for split in ('S1','S2'):
        for seed in (0,1,2):
            parent=R/'evidence/receipts/H2'
            p=json.loads((parent/'ALPHA_D3'/f'{split}_eval{seed}.json').read_text())
            b=json.loads((parent/'ALPHA'/f'{split}_eval{seed}.json').read_text())
            assert all((p[k]-b[k])*(1 if k in ('DES','DCS') else -1)>0 for k in ('DES','DCS','MMD2','CSS'))
    with core.numeric_lock():
        h5ad(R/'predictions/H2/ALPHA_D3.npz','H2')

if __name__=='__main__':main()
