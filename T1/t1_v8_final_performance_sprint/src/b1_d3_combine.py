"""B1_D3 is generated jointly with matched B1 rows in cross-horizon runner."""
from d3_cross_horizon import generate,evaluate
if __name__=='__main__':
 import sys
 if sys.argv[1:]!=['reuse']:raise SystemExit('Use python -B b1_d3_combine.py reuse to evaluate the already sealed H3 matrix; no second generation.')
 evaluate('H3')
