"""Refine the MWU proof using a sufficient BH bound on the tested effect set.

With G total genes and E effect genes, if the largest effect p <= alpha*E/G,
the full BH ordered list has at least E p-values below its E-th threshold.
Thus every effect gene passes full BH irrespective of non-effect p-values.
Non-effect genes are excluded by the effect floor. No extra expression read.
"""
from common import *

def main():
    source=ROOT/'evidence/STRICT_DE_DEFINITION_CHECK.csv'
    with source.open() as f: rows=list(csv.DictReader(f))
    result=[]
    for summary in (r for r in rows if r['row_type']=='SUMMARY'):
        genes=[r for r in rows if r['row_type']=='EFFECT_GENE' and
               r['window']==summary['window'] and r['split']==summary['split']]
        E=int(summary['effect_genes_tested']);G=int(summary['genes'])
        assert len(genes)==E
        assert len({r['gene_index'] for r in genes})==E
        p=np.asarray([float(r['raw_p_value']) for r in genes])
        valid=np.all(np.isfinite(p)) and np.all((p>=0)&(p<=1))
        bound=.05*E/G
        proven=bool(valid and (E==0 or p.max()<=bound) and summary['effect_sets_exact']=='True')
        result.append(dict(window=summary['window'],split=summary['split'],
            status='CERTIFIED_DE_SET_EQUIVALENT' if proven else 'NOT_CERTIFIED',
            proof='ALL_EFFECT_P_LE_ALPHA_TIMES_EFFECT_COUNT_OVER_FULL_GENE_COUNT',
            effect_genes=E,total_genes=G,max_effect_p=float(p.max()) if E else 0.,
            BH_sufficient_threshold=bound,original_Bonferroni_status=summary['status'],
            cache_effect_sets_exact=summary['effect_sets_exact'],
            input_MWU_evidence_SHA=sha(source),
            limitation='DE set only; not full server scorer/PCA/sampling/calibration certification'))
    table(ROOT/'evidence/DE_BH_SUFFICIENT_PROOF.csv',result)
    print('BH_EFFECT_SET_PROOF',[(r['window'],r['split'],r['status']) for r in result],flush=True)

if __name__=='__main__':main()
