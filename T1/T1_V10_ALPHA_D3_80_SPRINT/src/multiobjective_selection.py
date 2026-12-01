from common import *
import collections
def main():
    rr=[]
    for path in sorted((ROOT/'evidence/receipts').glob('*/*/*.json')):
        x=json.loads(path.read_text());rr.append(dict(window=x['window'],candidate=x['candidate'],split=x['split'],eval_seed=x['eval_seed'],
            **x['raw'],up_hits=x['up_hits'],down_hits=x['down_hits'],**{f'MMD_scale{k}':v for k,v in zip((.25,.5,1,2,4),x['MMD_components'])},
            prediction_SHA=x['prediction_SHA'],biological_units='UNKNOWN_NOT_TECHNICAL_SEEDS',evidence_class='DEV'))
    base={(x['window'],x['split'],x['eval_seed']):x for x in rr if x['candidate']=='BASE'}
    paired=[]
    for x in rr:
        b=base[(x['window'],x['split'],x['eval_seed'])];z=dict(x)
        z.update({f'delta_{k}':x[k]-b[k] for k in ('DES','DCS','MMD','CSS')})
        z['four_metric_Pareto']=int(z['delta_DES']>=-1e-12 and z['delta_DCS']>=-1e-12 and z['delta_MMD']<=1e-12 and z['delta_CSS']<=1e-12 and any(abs(z['delta_'+k])>1e-12 for k in ('DES','DCS','MMD','CSS')))
        paired.append(z)
    groups=collections.defaultdict(list)
    for x in paired:groups[(x['window'],x['candidate'])].append(x)
    summary=[]
    for (window,name),g in groups.items():
        z=dict(window=window,candidate=name,evaluation_cells=len(g),Pareto_cells=sum(x['four_metric_Pareto'] for x in g),
            independent_biological_units='UNKNOWN',status='BASELINE' if name=='BASE' else 'GO_TECHNICAL_MECHANISM' if all(x['four_metric_Pareto'] for x in g) else 'NO_GO_STRICT_PROMOTION')
        for k in ('DES','DCS','MMD','CSS'):
            z[k+'_mean']=float(np.mean([x[k] for x in g]));z['delta_'+k+'_mean']=float(np.mean([x['delta_'+k] for x in g]))
            z['worst_'+k+'_delta']=float((min if k in ('DES','DCS') else max)(x['delta_'+k] for x in g))
            z['delta_'+k+'_min']=float(min(x['delta_'+k] for x in g));z['delta_'+k+'_max']=float(max(x['delta_'+k] for x in g))
        z['distribution_mean_gain']=bool(z['delta_MMD_mean']<0 and z['delta_CSS_mean']<0)
        z['direction_mean_protected']=bool(z['delta_DES_mean']>=0 and z['delta_DCS_mean']>=0)
        summary.append(z)
    table(ROOT/'evidence/PAIRED_FOUR_METRICS.csv',paired);table(ROOT/'evidence/MULTIOBJECTIVE_RESULTS.csv',summary)
    table(ROOT/'evidence/SELECTOR_COMPARISON.csv',[x for x in summary if x['candidate'] in ('BASE','STRATIFIED','COVERAGE','MODULE_SELECT')])
    table(ROOT/'evidence/ALPHA_COMPOSITION_ABLATION.csv',[x for x in summary if x['candidate'] in ('BASE','HIERARCHICAL','SUPPORT_AWARE')])
    table(ROOT/'evidence/MODULE_CALIBRATION.csv',[x for x in summary if x['candidate'] in ('BASE','MODULE_VAR','BLOCK_COV','SHUFFLED_STATE','SHUFFLED_MODULE','ABUNDANCE_ONLY','NO_D3_COV')])
    for z in summary:print(json.dumps(z),flush=True)
if __name__=='__main__':main()
