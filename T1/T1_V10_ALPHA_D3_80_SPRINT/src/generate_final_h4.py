"""Small source-only H4 exploration after historical mechanism evaluation.

New files remain EXPLORATORY. No submission client, key, target or scorer.
"""
from common import *
import anndata as ad
import pandas as pd
import gene_module_variogram as M
import constrained_dependency as C
import tangent_dependency as T
from train_candidates import freeze_model
from multiscale_distribution import kernel_distance,pair_variogram
def load_summary():
    import csv
    with (ROOT/'evidence/MULTIOBJECTIVE_RESULTS.csv').open() as f:return list(csv.DictReader(f))
def main():
    summary=load_summary();h2={x['candidate']:x for x in summary if x['window']=='H2'}
    candidates=[]
    # Restrict to actually measured new dependency mechanisms. The strict gate
    # remains unchanged; exploratory selection never confers promotion.
    for name in ('TANGENT_DEPENDENCY','BALANCED_BLOCK'):
        if name not in h2:continue
        r=h2[name]
        if float(r['delta_MMD_mean'])<0 and float(r['delta_CSS_mean'])<0:candidates.append(name)
    if not candidates:
        save(ROOT/'evidence/H4_GENERATION_DECISION.json',dict(status='NOT_RUN_NO_VALIDATED_DISTRIBUTION_MECHANISM',
            reason='No new source-trained dependency candidate improved both development distribution metrics; champion retained',official_calls=0))
        return
    # At most one dependence candidate. Prefer unchanged DE information if
    # available; no target-informed amplitude or hidden-score calculation.
    name='TANGENT_DEPENDENCY' if 'TANGENT_DEPENDENCY' in candidates else candidates[0]
    save(ROOT/'configs/FINAL_H4_GENERATION_PROTOCOL.json',dict(candidate=name,locked_before_H4_generation=True,
        parameters='Exact historically tested source-only algorithm and numerical constraints; refit moments at origin10.5,past9.5',
        historical_record=h2[name],evidence_class='EXPLORATORY',official_submissions=0,
        promotion='Original strict gate only; H2 distribution gains alone do not prove H4 accuracy',
        biological_independence='UNKNOWN for early source; perturbation is technical robustness only'))
    U=unit('H4');a=core.arrays(ROOT/'champion/SOURCE_LINEAGE.npz');rows=a['rows'];labels=U['raw_labels'][rows]
    champfile=ROOT/'champion/ALPHA_L1_D3_H4_EXPLORATORY.h5ad';champ=ad.read_h5ad(champfile);p=champ.X.toarray().astype('f4')
    source_d3=read_model('H4');check,_=v.emit(source_d3,U['x'][rows],labels,window='H4');np.testing.assert_array_equal(check,p);del check
    space=M.feature_space(U,'H4');model=M.fit(U,'H4',space,source_d3['features'])
    freeze_model(ROOT/'experiments/H4/MODULE_MODEL.npz',model)
    with (ROOT/'experiments/H4/SOURCE_SPACE.npz').open('xb') as f:np.savez_compressed(f,**{k:x for k,x in space.items() if isinstance(x,np.ndarray)})
    method=T.transform if name=='TANGENT_DEPENDENCY' else C.balance
    pred,tr=method(p,labels,model);iv=core.integrity(pred,U['ids'][rows]);assert np.array_equal(pred==0,p==0)
    assert np.any(pred!=p),'No nonidentity candidate; do not materialize a renamed champion'
    outname='V10_H4_'+name+'_EXPLORATORY';path=ROOT/'predictions'/(outname+'.h5ad')
    data=ad.AnnData(sparse.csr_matrix(pred),obs=pd.DataFrame(index=[f'pred_{i:04d}' for i in range(3000)]),var=pd.DataFrame(index=core.panel()))
    data.write_h5ad(path,compression='gzip');back=ad.read_h5ad(path)
    np.testing.assert_array_equal(back.X.toarray(),pred);np.testing.assert_array_equal(back.var_names.to_numpy(str),core.panel())
    f=space['features'];z0=(p[:,f]-space['center'])/space['scale']@space['axes'].T;z1=(pred[:,f]-space['center'])/space['scale']@space['axes'].T
    rng=np.random.default_rng(968);chosen=rng.choice(3000,1000,False);i=rng.integers(32285,size=20000);j=rng.integers(32285,size=20000)
    equal=i==j
    while equal.any():j[equal]=rng.integers(32285,size=equal.sum());equal=i==j
    va=pair_variogram(p,i,j,chosen);vb=pair_variogram(pred,i,j,chosen)
    # A fixed 10% origin-cell deletion refit, preserving the already-frozen
    # feature/module coordinate definitions. Not a new biological replicate.
    keep=np.sort(rng.choice(U['x'].shape[0],int(.9*U['x'].shape[0]),False));pert=dict(U)
    pert['x']=U['x'][keep];pert['raw_labels']=U['raw_labels'][keep]
    pertmodel=M.fit(pert,'H4',space,source_d3['features']);pertpred,pt=method(p,labels,pertmodel)
    delta=pred.astype(float)-p;deltap=pertpred.astype(float)-p
    risk=dict(candidate=outname,evidence_class='EXPLORATORY',historical_gate=h2[name]['status'],
        changed_cells=int(np.any(pred!=p,axis=1).sum()),changed_genes=int(np.any(pred!=p,axis=0).sum()),
        source_ID_overlap_with_champion=3000,parent_and_fine_quotas_exactly_preserved=True,
        pseudobulk_shift_vs_champion_L2=float(np.linalg.norm(pred.mean(0)-p.mean(0))),
        RMS_expression_update=float(np.sqrt(np.mean(delta*delta))),
        full_source_PCA16_covariance_shift_Fro=float(np.linalg.norm(np.cov(z1,rowvar=False)-np.cov(z0,rowvar=False))),
        source_kernel_five_scales=kernel_distance(z0[chosen],z1[chosen]),
        random_pair_variogram_shift_MSE=float(np.mean((vb-va)**2)),
        CP10K_max_abs_error=iv['CP10K_max_abs_error'],zero_support_exact=True,unique_source_ids=3000,
        unique_expression_patterns=len({hashlib.sha256(a.tobytes()).digest() for a in pred}),
        largest_gene_fraction_max=float(np.expm1(pred.astype(float)).max()/10000),
        perturbation='10% lawful origin-cell deletion; technical resampling, not independent biological validation',
        perturbation_RMS_delta=float(np.sqrt(np.mean((deltap-delta)**2))),
        perturbation_update_cosine=float(np.sum(delta*deltap)/max(np.linalg.norm(delta)*np.linalg.norm(deltap),1e-30)),
        target_E12_5_metrics='UNKNOWN_NOT_SCORED',official_calls=0)
    states=[]
    for s in sorted(set(labels)):
        ix=labels==s
        states.append(dict(candidate=outname,state=s,cells=int(ix.sum()),parent=core.parent_of(s),
            mean_shift_L2=float(np.linalg.norm(pred[ix].mean(0)-p[ix].mean(0))),
            variance_shift_L2=float(np.linalg.norm(pred[ix].var(0)-p[ix].var(0))),
            zero_pattern_equal=True,source_cutoff=10.5,target_truth_read=False))
    seal=dict(status='ROUNDTRIP_PASS',candidate=outname,h5ad_SHA=sha(path),matrix_SHA=digest(pred),source_champion_SHA=sha(champfile),
        integrity=iv,trace=tr,source=U['binding'],training_stages=[9.5,10.5],model_parameters_SHA=sha(ROOT/'experiments/H4/MODULE_MODEL.npz'),
        source_lineage_SHA=sha(ROOT/'champion/SOURCE_LINEAGE.npz'),source_panel_SHA=digest(core.panel()),
        generation_protocol_SHA=sha(ROOT/'configs/FINAL_H4_GENERATION_PROTOCOL.json'),evidence_class='EXPLORATORY',
        hidden_E12_5_read=False,official_calls=0,strict_promotion_passed=h2[name]['status']=='GO_TECHNICAL_MECHANISM',created=now())
    save(ROOT/'manifests/H4_NEW_CANDIDATE_SEAL.json',seal);save(ROOT/'evidence/H4_SOURCE_RISK_DETAIL.json',risk)
    table(ROOT/'evidence/H4_RISK_ANALYSIS.csv',[dict(k=key,value=json.dumps(value) if isinstance(value,list) else value) for key,value in risk.items()])
    table(ROOT/'evidence/H4_STATE_RISK.csv',states)
    print('H4_EXPLORATORY_GENERATED',outname,seal['h5ad_SHA'],risk,flush=True)
if __name__=='__main__':
    with lock():main()
