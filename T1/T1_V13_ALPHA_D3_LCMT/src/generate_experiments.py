"""Predictor-only execution. All variants sealed before their historical scores."""
from common import *
import champion_generator as CG
import gc,argparse
def packet(window,name,p,rows,U,trace):
    order=np.argsort(np.asarray(U['ids'])[rows],kind='stable')
    rows=np.asarray(rows)[order];p=np.asarray(p)[order]
    assert len(rows)==3000 and len(set(rows))==3000
    ids=U['ids'][rows];iv=core.integrity(p,ids)
    path=ROOT/'experiments'/window/(name+'.npz')
    npz(path,prediction=p,rows=rows,ids=ids)
    save(path.with_suffix('.json'),dict(window=window,candidate=name,prediction_SHA=digest(p),packet_SHA=sha(path),
        rows_SHA=digest(rows),source=U['binding'],integrity=iv,trace=trace,
        origin=core.WINDOWS[window]['origin'],target_used=False,evidence_class='EXPLORATORY' if window=='H4' else 'DEV',created=now()))
    print('PACKET',window,name,iv,flush=True)
def maturity_summary(window,U,rows,rr,scores,eligible,tag):
    result=[]
    for i,state in enumerate(U['names']):
        orig=rows[U['labels'][rows]==i];new=rr[U['labels'][rr]==i];pool=np.flatnonzero(U['labels']==i)
        added=np.setdiff1d(new,orig);removed=np.setdiff1d(orig,new)
        result.append(dict(window=window,candidate=tag,state=state,parent=core.parent_of(state),quota=len(orig),
            pool=len(pool),eligible_cells=int(eligible[pool].sum()),replacements=len(added),
            original_maturity_mean=float(scores[orig].mean()) if len(orig) else None,
            new_maturity_mean=float(scores[new].mean()) if len(new) else None,
            original_maturity_sd=float(scores[orig].std()) if len(orig) else None,
            new_maturity_sd=float(scores[new].std()) if len(new) else None,
            original_weight_mean=float(U['wf'][orig].mean()) if len(orig) else None,
            new_weight_mean=float(U['wf'][new].mean()) if len(new) else None,
            new_min_maturity=float(scores[new].min()) if len(new) else None,
            added_rows=';'.join(map(str,added)),removed_rows=';'.join(map(str,removed)),
            original_source_ids_preserved=len(orig)-len(removed),fine_quota_exact=len(orig)==len(new)))
    return result
def run(window):
    from maturity_model import fit_maturity,score_maturity
    from lcmt_selector import select
    U=CG.source(window);rows=U['baseline_rows'];p,tr,rows=CG.emit(window,U,rows)
    verified=CG.verify(window,U,p,rows)
    save(ROOT/'manifests'/f'{window}_BASELINE_EXACT.json',verified)
    packet(window,'BASE',p,rows,U,dict(frozen_D3=tr,exact=verified))
    baseline=p;state_rows=[]
    if window in ('H1','H3'):
        scores=np.zeros(len(U['ids']));eligible=np.zeros(len(scores),bool)
        npz(ROOT/'models'/f'{window}_MATURITY_SCORES.npz',scores=scores,eligible=eligible,ids=U['ids'])
        save(ROOT/'models'/f'{window}_MATURITY.json',dict(status='NOT_IDENTIFIABLE_NO_PAST_NATIVE_TIME_PAIR',
            direction='NO_DIRECTION_LEARNED',all_cells_zero=True))
        for method in ('REWEIGHT','STRATIFIED'):
            for fraction in (.05,.10):
                rr,trace=select(U,rows,scores,eligible,fraction,method)
                np.testing.assert_array_equal(rr,rows)
                name=f'LCMT_{method}_B{int(fraction*100):02d}'
                # Matrix alias with an explicit failed maturity prerequisite; no duplicate large payload.
                save(ROOT/'experiments'/window/(name+'.alias.json'),dict(candidate=name,alias='BASE',
                    prediction_SHA=digest(p),status='FALLBACK_IDENTITY_NO_PAST_SUPERVISION',trace=trace))
                state_rows+=maturity_summary(window,U,rows,rr,scores,eligible,name)
        del p,baseline
    else:
        past=8.5 if window=='H2' else 9.5
        xp,lp,ip,bp=core.official(past)
        print('FIT_MATURITY',window,past,core.WINDOWS[window]['origin'],flush=True)
        parents={str(s):core.parent_of(str(s)) for s in set(lp)|set(U['raw_labels'])}
        model=fit_maturity(xp,np.asarray(lp,str),U['x'],np.asarray(U['raw_labels'],str),core.panel(),parents,seed=1301)
        freeze_tree(ROOT/'models'/f'{window}_MATURITY.npz',model)
        scores,eligible,diag=score_maturity(model,U['x'],np.asarray(U['raw_labels'],str))
        npz(ROOT/'models'/f'{window}_MATURITY_SCORES.npz',scores=scores,eligible=eligible,ids=U['ids'])
        save(ROOT/'evidence'/f'{window}_MATURITY_SCORING.json',diag)
        save(ROOT/'models'/f'{window}_TRAINING_SEAL.json',dict(created=now(),cutoff=core.WINDOWS[window]['origin'],
            past=bp,origin=U['binding'],past_ids_SHA=digest(ip),origin_ids_SHA=digest(U['ids']),
            model_SHA=sha(ROOT/'models'/f'{window}_MATURITY.npz'),metadata_SHA=sha(ROOT/'models'/f'{window}_MATURITY.json'),
            scorer_imported=False,target_used=False,source_label_independence='NOT_IDENTIFIABLE_STAGE_AND_FILE_CONFOUNDED',
            code_SHA={x.name:sha(x) for x in sorted((ROOT/'src').glob('*.py'))}))
        configs=[]
        for method in ('REWEIGHT','STRATIFIED'):
            for fraction in (.05,.10):configs.append((f'LCMT_{method}_B{int(fraction*100):02d}',method,fraction,scores,eligible))
        if window=='H2':
            rng=np.random.default_rng(1301);random=rng.normal(size=len(scores))
            abundance=np.asarray(U['x'].sum(1)).ravel()
            for name,control in [('REVERSED_MATURITY',-scores),('RANDOM_RANK',random),('EXPRESSION_ABUNDANCE',abundance)]:
                configs.append((name,'REWEIGHT',.10,control,eligible))
            shuffled=fit_maturity(xp,np.asarray(lp,str),U['x'],np.asarray(U['raw_labels'],str),core.panel(),parents,seed=1301,shuffle_stage=True)
            freeze_tree(ROOT/'models'/f'{window}_SHUFFLED_STAGE.npz',shuffled)
            ss,se,sd=score_maturity(shuffled,U['x'],np.asarray(U['raw_labels'],str))
            save(ROOT/'evidence'/f'{window}_SHUFFLED_STAGE_SCORING.json',sd)
            configs.append(('SHUFFLED_STAGE_MODEL','REWEIGHT',.10,ss,se))
            raw=U['x'][rows].toarray().astype('f4')
            packet(window,'ZERO_SOURCE_EXPRESSION',raw,rows,U,dict(D3=False,selector='Exact ALPHA source cells, expression unedited'));del raw
            full_rows=load(V7/'experiments/selections'/window/'TOPK_W.npz')['rows']
            full,ft,full_rows=CG.emit(window,U,full_rows)
            packet(window,'FULL_TOPK_D3',full,full_rows,U,dict(D3=ft,composition='Original FULL/TOPK quotas; contextual strong baseline, not fixed-ALPHA-quota treatment'));del full
        for name,method,fraction,sc,ok in configs:
            rr,trace=select(U,rows,sc,ok,fraction,method,seed=1301)
            rr=core.canonical(rr,U['ids'])
            np.testing.assert_array_equal(np.bincount(U['labels'][rr],minlength=len(U['names'])),U['quotas'])
            state_rows+=maturity_summary(window,U,rows,rr,scores,eligible,name)
            if np.array_equal(rr,rows):
                save(ROOT/'experiments'/window/(name+'.alias.json'),dict(candidate=name,alias='BASE',
                    prediction_SHA=digest(baseline),status='EXECUTED_SELECTOR_IDENTITY',trace=trace));continue
            pred,dt,rr=CG.emit(window,U,rr)
            # Frozen D3 is rowwise: retained donors must retain exact expressions.
            common,i0,i1=np.intersect1d(rows,rr,return_indices=True)
            np.testing.assert_array_equal(pred[i1],baseline[i0])
            packet(window,name,pred,rr,U,dict(selector=trace,D3=dt,
                retained_source_expression_bitwise_equal=True,replacements=3000-len(common),maturity_model_SHA=sha(ROOT/'models'/f'{window}_MATURITY.npz')))
            del pred;gc.collect()
        del xp,model,baseline,p
    table(ROOT/'evidence'/f'{window}_SELECTION_DETAIL.csv',state_rows)
    save(ROOT/'experiments'/window/'GENERATION_COMPLETE.json',dict(created=now(),window=window,
        cutoff=core.WINDOWS[window]['origin'],all_variants_source_only=True,scorer_imported=False,
        source=U['binding'],source_ID_SHA=digest(U['ids']),names=U['names'],fine_quotas=U['quotas'],
        packets={x.name:sha(x) for x in sorted((ROOT/'experiments'/window).glob('*.npz'))},
        alias_files={x.name:sha(x) for x in sorted((ROOT/'experiments'/window).glob('*.alias.json'))}))
    print('WINDOW_GENERATION_COMPLETE',window,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('window',choices=['H1','H2','H3','H4']);a=ap.parse_args();command()
    with lock():run(a.window)

