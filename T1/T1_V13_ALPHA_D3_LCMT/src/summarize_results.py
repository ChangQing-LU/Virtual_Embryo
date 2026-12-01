"""All fixed cells and worst regressions, without a hidden-score conversion."""
from common import *
METRICS=('DES','DCS','MMD','CSS')
def main():
    rows=[];paired=[];mmd=[];summary=[]
    for window in ('H1','H2','H3'):
        folder=ROOT/'evidence/receipts'/window
        if not folder.exists():continue
        records={}
        for f in sorted(folder.glob('*/*.json')):
            z=json.loads(f.read_text());records[(z['candidate'],z['split'],z['eval_seed'])]=z
        for (name,split,seed),z in records.items():
            b=records[('BASE',split,seed)];raw=z['raw'];delta={k:raw[k]-b['raw'][k] for k in METRICS}
            gains=[delta[k] if k in ('DES','DCS') else -delta[k] for k in METRICS]
            common=dict(window=window,candidate=name,split=split,eval_seed=seed,status=z['status'],
                        evidence_class='DEV',biological_independent_samples='UNKNOWN; technical seeds are not embryos')
            rows.append(dict(**common,**raw,up_hits=z['up_hits'],down_hits=z['down_hits'],
                gene_pair_count=z['gene_pair_count'],prediction_SHA=z['prediction_SHA'],reference_SHA=z['reference_SHA']))
            paired.append(dict(**common,**{'delta_'+k:delta[k] for k in METRICS},
                all_four_nondegrading=all(g>=-1e-12 for g in gains),all_four_strict=all(g>1e-12 for g in gains),
                DES_DCS_protected=delta['DES']>=-1e-12 and delta['DCS']>=-1e-12,
                MMD_CSS_improved=delta['MMD']<0 and delta['CSS']<0))
            for j,scale in enumerate((.25,.5,1,2,4)):
                mmd.append(dict(**common,scale=scale,MMD2=z['MMD_components'][j],baseline_MMD2=b['MMD_components'][j],
                                delta_MMD2=z['MMD_components'][j]-b['MMD_components'][j]))
        names=sorted({k[0] for k in records})
        for name in names:
            zz=[r for r in rows if r['window']==window and r['candidate']==name]
            pp=[r for r in paired if r['window']==window and r['candidate']==name]
            r=dict(window=window,candidate=name,score_cells=len(zz),
                   pareto_cells=sum(p['all_four_nondegrading'] for p in pp),
                   strict_four_cells=sum(p['all_four_strict'] for p in pp),
                   DES_DCS_protected_cells=sum(p['DES_DCS_protected'] for p in pp),
                   distribution_improved_cells=sum(p['MMD_CSS_improved'] for p in pp))
            for k in METRICS:
                r['mean_'+k]=float(np.mean([z[k] for z in zz]))
                values=[p['delta_'+k] for p in pp];r['mean_delta_'+k]=float(np.mean(values))
                r['worst_delta_'+k]=float(min(values) if k in ('DES','DCS') else max(values))
            identity=all(all(abs(p['delta_'+k])<=1e-12 for k in METRICS) for p in pp)
            r['status']='FALLBACK_IDENTITY' if identity and name.startswith('LCMT') else (
                'GO_DEV_FOUR_METRIC_PROTECTION' if name.startswith('LCMT') and r['pareto_cells']==6 and r['distribution_improved_cells']>0 else
                'NO_GO_DEV_PROMOTION' if name.startswith('LCMT') else 'CONTEXT_BASELINE_OR_NEGATIVE_CONTROL')
            r['formal_champion_replacement']=False;summary.append(r)
    table(ROOT/'evidence/RAW_FOUR_METRICS.csv',rows)
    table(ROOT/'evidence/PAIRED_FOUR_METRICS.csv',paired)
    table(ROOT/'evidence/FIVE_SCALE_MMD.csv',mmd)
    table(ROOT/'evidence/MODEL_COMPARISON.csv',summary)
    negative=[r for r in rows if r['candidate'] in ('REVERSED_MATURITY','RANDOM_RANK','EXPRESSION_ABUNDANCE','SHUFFLED_STAGE_MODEL')]
    table(ROOT/'evidence/NEGATIVE_CONTROLS.csv',negative)
    maturity=[]
    for window in ('H2','H4'):
        p=ROOT/'models'/f'{window}_MATURITY.npz'
        if not p.exists():continue
        model=thaw_tree(p)
        for state,z in model['states'].items():
            maturity.append(dict(window=window,state=state,parent=z['parent'],eligible=z['eligible'],
                n_past=z['n_past'],n_origin=z['n_origin'],reason=z['reason'],
                DEV_AUC=z.get('dev_auc'),DEV_reversed_AUC=z.get('dev_reversed_score_auc'),
                DEV_q=z.get('dev_q'),DEV_standardized_effect=z.get('dev_standardized_effect'),
                biological_independence=False,source_file_stage_confounded=True,
                raw_depth_available=False,**{'origin_corr_'+k:v for k,v in z.get('dev_nuisance_correlations_origin',{}).items()}))
    table(ROOT/'evidence/MATURITY_DIRECTION.csv',maturity)
    h2=[r for r in summary if r['window']=='H2' and r['candidate'].startswith('LCMT')]
    direction_file=ROOT/'evidence/MATURITY_FORWARD_DIRECTION.csv'
    passed=[]
    if direction_file.exists():
        with direction_file.open() as f:directions=list(csv.DictReader(f))
        forward=any(float(r.get('future_minus_origin_mean',0) or 0)>0 and r.get('eligible','').lower()=='true' for r in directions)
    else:forward=False
    for r in h2:
        if r['mean_delta_DES']>=0 and r['mean_delta_DCS']>=0 and r['mean_delta_MMD']<0 and r['mean_delta_CSS']<0 and r['pareto_cells']>=4 and forward:passed.append(r['candidate'])
    save(ROOT/'configs/LOCAL_BRANCH_DECISION.json',dict(created=now(),eligible_historical_models=passed,
        status='ELIGIBLE_FOR_LOCAL_DIRECTION_STUDY' if passed else 'NOT_RUN_HISTORICAL_DIRECTION_DISTRIBUTION_GATE_NOT_MET',
        preregistered_gate=json.loads((ROOT/'configs/EXPERIMENT_PROTOCOL.json').read_text())['local_gate'],
        no_local_model_fitted=not bool(passed),no_parameter_search=True))
    print('SUMMARY',json.dumps(clean(h2)),flush=True)
if __name__=='__main__':command();main()
