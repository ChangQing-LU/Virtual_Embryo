"""Evaluate all-gene directions of source-conditional programs, not a generator.

The source-conditioned DE candidate is the already-sealed ABUNDANCE_ONLY
module-gain ablation. No global target-expression displacement is fitted.
"""
from common import *
from scipy.stats import spearmanr
sys.path.insert(0,str(V7/'src'))
from evaluation import load
def main():
    rows=[]
    for window in ('H1','H2','H3'):
        folder=ROOT/'experiments'/window
        for split in ('S1','S2'):
            scorer=load(window,split);truth=scorer.tm-scorer.rm
            for p in sorted(folder.glob('*.npz')):
                j=p.with_suffix('.json')
                if not j.exists() or 'prediction_SHA' not in json.loads(j.read_text()):continue
                pred=core.arrays(p)['prediction'];delta=pred.mean(0)-scorer.rm
                cosine=float(delta@truth/max(np.linalg.norm(delta)*np.linalg.norm(truth),1e-30))
                signal=np.abs(truth)>=.25
                top=np.argsort(-np.abs(delta),kind='stable')[:1000];tt=np.argsort(-np.abs(truth),kind='stable')[:1000]
                up=np.argsort(-delta)[:len(scorer.up)];dn=np.argsort(delta)[:len(scorer.dn)]
                rows.append(dict(window=window,candidate=p.stem,split=split,allgene_direction_cosine=cosine,
                    allgene_Spearman=float(spearmanr(delta,truth).statistic),
                    effect_gene_sign_accuracy=float((np.sign(delta[signal])==np.sign(truth[signal])).mean()),
                    top1000_abs_direction_overlap=len(set(top)&set(tt))/1000,
                    up_hits=len(set(up)&set(scorer.up)),up_total=len(scorer.up),
                    down_hits=len(set(dn)&set(scorer.dn)),down_total=len(scorer.dn),
                    source_abundance_Spearman=float(spearmanr(delta,scorer.rm).statistic),
                    expression_genes=len(delta),evidence='DEV HISTORICAL_EVALUATION_ONLY',
                    target_feature_selection_for_predictor=False,reference_SHA=scorer.meta['stats_verified_sha256']))
    table(ROOT/'evidence/DE_PROGRAM_DIAGNOSTIC.csv',rows)
    print('DE_PROGRAM_DIAGNOSTIC_COMPLETE',len(rows),flush=True)
if __name__=='__main__':
    with lock():main()
