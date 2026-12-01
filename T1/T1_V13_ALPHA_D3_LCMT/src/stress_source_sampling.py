"""One fixed deletion stress; technical resampling, never biological replication.

No selector, coefficient or budget is optimized. Frozen real candidates stay
unchanged; stress models are tagged diagnostics and do not generate H5ADs.
"""
from common import *
from maturity_model import fit_maturity,score_maturity
from frontier_repair import frontier
from lcmt_selector import select
import champion_generator as CG
from scipy.stats import spearmanr
import gc
def main():
    save(ROOT/'configs/SOURCE_STRESS_PROTOCOL.json',dict(created=now(),seed=1302,
        deletion_fraction=.10,windows=['H2','H4'],selector='LCMT_FRONTIER_REWEIGHT_B05',
        fitting='One90% source-cell deletion fit for past and origin; score original full source pool',
        no_hyperparameter_selection=True,biological_independence=False,no_candidate_update=True))
    rows=[]
    for window in ('H2','H4'):
        U=CG.source(window);past=8.5 if window=='H2' else 9.5;xp,lp,ip,bp=core.official(past)
        rng=np.random.default_rng(1302)
        pi=np.sort(rng.choice(len(lp),int(.9*len(lp)),replace=False));oi=np.sort(rng.choice(len(U['ids']),int(.9*len(U['ids'])),replace=False))
        parents={str(s):core.parent_of(str(s)) for s in set(lp)|set(U['raw_labels'])}
        model=fit_maturity(xp[pi],np.asarray(lp,str)[pi],U['x'][oi],np.asarray(U['raw_labels'],str)[oi],core.panel(),parents,seed=1301)
        freeze_tree(ROOT/'models'/f'{window}_SOURCE_DELETION_DIAGNOSTIC.npz',model)
        sc,ok,diag=score_maturity(model,U['x'],np.asarray(U['raw_labels'],str))
        save(ROOT/'evidence'/f'{window}_SOURCE_DELETION_SCORING.json',diag)
        origscore=load(ROOT/'models'/f'{window}_MATURITY_SCORES.npz')
        base=U['baseline_rows'];frozen=load(ROOT/'experiments'/window/'LCMT_FRONTIER_REWEIGHT_B05.npz')['rows']
        mask=frontier(U,base,ok,.05);rr,tr=select(U,base,sc,ok,.05,'REWEIGHT',exchange_mask=mask)
        rr=core.canonical(rr,U['ids'])
        npz(ROOT/'experiments'/f'{window}_SOURCE_DELETION_DIAGNOSTIC.npz',rows=rr,scores=sc,eligible=ok,ids=U['ids'],
            past_training_rows=pi,origin_training_rows=oi)
        for label,state in enumerate(U['names']):
            pool=np.flatnonzero(U['labels']==label);both=pool[ok[pool]&origscore['eligible'][pool]]
            correlation=None
            if len(both)>2 and np.std(sc[both])>1e-12 and np.std(origscore['scores'][both])>1e-12:
                correlation=float(spearmanr(sc[both],origscore['scores'][both]).statistic)
            b=base[U['labels'][base]==label];a=frozen[U['labels'][frozen]==label];s=rr[U['labels'][rr]==label]
            added=np.setdiff1d(a,b);stress_added=np.setdiff1d(s,b);union=np.union1d(added,stress_added)
            rows.append(dict(window=window,state=state,quota=len(b),source_cells=len(pool),
                frozen_eligible_cells=int(origscore['eligible'][pool].sum()),stress_eligible_cells=int(ok[pool].sum()),
                within_state_maturity_Spearman=correlation,frozen_added_cells=len(added),stress_added_cells=len(stress_added),
                added_ID_intersection=len(np.intersect1d(added,stress_added)),added_ID_Jaccard=float(len(np.intersect1d(added,stress_added))/len(union)) if len(union) else None,
                total_selected_ID_overlap=len(np.intersect1d(a,s)),source_sampling='90% fixed source-cell deletion, not independent embryos',
                no_frozen_model_update=True,source_prefix=f'{past}->{core.WINDOWS[window]["origin"]}'))
        del U,xp,model;core.unit.cache_clear();core.official.cache_clear();gc.collect()
    table(ROOT/'evidence/SOURCE_SAMPLING_STABILITY.csv',rows)
    save(ROOT/'manifests/SOURCE_STRESS_COMPLETE.json',dict(status='EXECUTED_DIAGNOSTIC_ONLY',created=now(),
        rows=len(rows),protocol_SHA=sha(ROOT/'configs/SOURCE_STRESS_PROTOCOL.json'),
        no_new_H5AD=True,no_target_scores=True,no_biological_replication_claim=True))
    print('SOURCE_DELETION_STRESS_COMPLETE',len(rows),flush=True)
if __name__=='__main__':
    command()
    with lock():main()
