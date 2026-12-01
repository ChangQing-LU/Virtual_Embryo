"""Offline CLI; all actual numerical computation uses the shared V7 lock."""
import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--window', required=True, choices=('H1', 'H2', 'H3'))
    parser.add_argument('--split', required=True, choices=('S1', 'S2'))
    parser.add_argument('--prediction', type=Path, required=True)
    parser.add_argument('--ids-field', default='source_ids')
    parser.add_argument('--pred-field', default='pred')
    parser.add_argument('--seed', type=int, choices=(0,1,2), default=0)
    parser.add_argument('--mmd-budget', type=int, default=2000)
    parser.add_argument('--css-budget', type=int, default=1500)
    parser.add_argument('--out', type=Path)
    a = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import core
    from evaluation import load, score_canonical
    with core.numeric_lock():
        with core.np.load(a.prediction, allow_pickle=False) as archive:
            pred = archive[a.pred_field]
            ids = archive[a.ids_field]
        scorer = load(a.window, a.split, mmd_budget=a.mmd_budget, css_budget=a.css_budget)
        result = dict(score=score_canonical(scorer,pred,ids,a.seed),meta=scorer.meta)
    if a.out:
        core.json_out(a.out,result)
    else:
        print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
