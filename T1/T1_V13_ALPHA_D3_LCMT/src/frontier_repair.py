"""One error-motivated repair: maturation restricted to the C1 cutoff frontier.

The nominal per-state replacement budget B also defines the frontier: the
lowest-C1 B eligible baseline donors and highest-C1 B eligible outsiders.
There is no extra fitted threshold or temperature, no quota/age model change.
M2's source quantile bins/target are still computed from ALL maturity-eligible
source cells; the frontier only restricts allowed exchanges.
"""
from common import *
from lcmt_selector import select
import champion_generator as CG
from generate_experiments import packet,maturity_summary
import gc
def frontier(U,baseline,eligible,fraction):
    mask=np.zeros(len(U['ids']),bool);used=np.zeros(len(mask),bool);used[baseline]=True
    for state in np.unique(U['labels'][baseline]):
        old=baseline[U['labels'][baseline]==state];B=int(np.floor(len(old)*fraction))
        if B==0:continue
        outgoing=old[eligible[old]]
        incoming=np.flatnonzero((U['labels']==state)&eligible&~used)
        outgoing=outgoing[np.lexsort((outgoing,U['wf'][outgoing]))[:B]]
        incoming=incoming[np.lexsort((incoming,-U['wf'][incoming]))[:B]]
        mask[outgoing]=True;mask[incoming]=True
    return mask
def preregister():
    if (ROOT/'configs/FRONTIER_REPAIR_PROTOCOL.json').exists():return
    rows=list(csv.DictReader((ROOT/'evidence/H2_SELECTION_DETAIL.csv').open()))
    loss={}
    for name in ('LCMT_REWEIGHT_B05','LCMT_REWEIGHT_B10','LCMT_STRATIFIED_B05','LCMT_STRATIFIED_B10'):
        rr=[r for r in rows if r['candidate']==name and int(r['replacements'])>0]
        n=sum(int(r['quota']) for r in rr)
        loss[name]=sum((float(r['new_weight_mean'])-float(r['original_weight_mean']))*int(r['quota']) for r in rr)/n
    receipts={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'evidence/receipts/H2').glob('*/*.json'))}
    save(ROOT/'configs/FRONTIER_REPAIR_PROTOCOL.json',dict(created=now(),status='ONE_BOUNDED_ERROR_MOTIVATED_REPAIR',
        observed_original_H2_receipts=receipts,observed_C1_mean_drops=loss,
        failure='Maturity-only replacement sacrificed baseline C1 support; no four-metric protection. This motivates a fixed source-weight frontier, not evidence that it is the sole cause.',
        rule='For fine quota q,budgetB=floor(q*f): eligible outgoing lowest-C1 B baseline rows; eligible incoming highest-C1 B outsiders; require positive maturity gain; original M2 quantile objective unchanged',
        fractions=[.05,.10],new_parameters=0,unchanged=['maturity coefficients','D3','fine quotas','source pool','evaluation protocol'],
        controls=['FRONTIER_REVERSED_MATURITY','FRONTIER_RANDOM_RANK','FRONTIER_EXPRESSION_ABUNDANCE'],control_fraction=.10,
        H4='Same fixed repair independent of H4 targets and with no state list chosen from H2 target direction; original candidates retained',
        stopping='No more repair/seed/threshold iterations in V13',
        frozen_original_selector_SHA=sha(ROOT/'configs/frozen_source/lcmt_selector_v1.py'),repaired_selector_SHA=sha(ROOT/'src/lcmt_selector.py'),
        official_calls=0,hidden_E12_5_reads=0))
def run(window):
    assert window in ('H2','H4');preregister()
    folder=ROOT/'experiments'/window;assert (folder/'GENERATION_COMPLETE.json').exists()
    U=CG.source(window);base=load(folder/'BASE.npz');rows=base['rows'];baseline=base['prediction']
    a=load(ROOT/'models'/f'{window}_MATURITY_SCORES.npz');scores=a['scores'];eligible=a['eligible']
    np.testing.assert_array_equal(a['ids'],U['ids'])
    variants=[]
    for method in ('REWEIGHT','STRATIFIED'):
        for f in (.05,.10):variants.append((f'LCMT_FRONTIER_{method}_B{int(f*100):02d}',method,f,scores))
    if window=='H2':
        for name,sc in [('REVERSED_MATURITY',-scores),('RANDOM_RANK',np.random.default_rng(1301).normal(size=len(scores))),
                        ('EXPRESSION_ABUNDANCE',np.asarray(U['x'].sum(1)).ravel())]:
            variants.append(('FRONTIER_'+name,'REWEIGHT',.10,sc))
    details=[];packets={};aliases={}
    for name,method,f,sc in variants:
        mask=frontier(U,rows,eligible,f)
        rr,trace=select(U,rows,sc,eligible,f,method,seed=1301,exchange_mask=mask)
        rr=core.canonical(rr,U['ids']);details+=maturity_summary(window,U,rows,rr,scores,eligible,name)
        trace.update(frontier_policy='Exact lowestB baseline/highestB outsiders under frozen C1',frontier_cells=int(mask.sum()),
                     repair_protocol_SHA=sha(ROOT/'configs/FRONTIER_REPAIR_PROTOCOL.json'))
        if np.array_equal(rr,rows):
            dest=folder/(name+'.alias.json');save(dest,dict(candidate=name,alias='BASE',prediction_SHA=digest(baseline),
                status='EXECUTED_FRONTIER_SELECTOR_IDENTITY',trace=trace));aliases[dest.name]=sha(dest);continue
        pred,dt,rr=CG.emit(window,U,rr)
        common,i0,i1=np.intersect1d(rows,rr,return_indices=True)
        np.testing.assert_array_equal(pred[i1],baseline[i0])
        np.testing.assert_array_equal(np.bincount(U['labels'][rr],minlength=len(U['names'])),U['quotas'])
        packet(window,name,pred,rr,U,dict(selector=trace,D3=dt,replacements=3000-len(common),
            retained_source_expression_bitwise_equal=True,maturity_model_SHA=sha(ROOT/'models'/f'{window}_MATURITY.npz')))
        dest=folder/(name+'.npz');packets[dest.name]=sha(dest);del pred;gc.collect()
    table(ROOT/'evidence'/f'{window}_FRONTIER_SELECTION_DETAIL.csv',details)
    save(folder/'FRONTIER_REPAIR_SEAL.json',dict(created=now(),window=window,packets=packets,aliases=aliases,
        source_only=True,target_used_for_repair_cell_selection=False,protocol_SHA=sha(ROOT/'configs/FRONTIER_REPAIR_PROTOCOL.json')))
    print('FRONTIER_REPAIR_COMPLETE',window,len(packets),len(aliases),flush=True)
if __name__=='__main__':
    command()
    with lock():run(sys.argv[1])
