from common import *
def main():
    save(ROOT/'configs/EXPERIMENT_PROTOCOL.json',dict(
        name='V13_LCMT_FIXED_1',created=now(),seed=1301,replacement_budgets=[.05,.10],
        M0='Exact ALPHA_D3 champion; H1/H3 corresponding frozen TOPK+D3 baseline',
        M1='Within matched native state, age-oriented maturity swaps; fixed fine quotas',
        M2='Maturity-quantile occupancy under bounded shift and lower/mid support protection',
        maturity='Train scalar age order from matched native fine states, condition on parent, residualize nuisance; DEV cell crossfit not embryo validation',
        predictor_prefix=dict(H1=[8.5],H2=[8.5,9.5],H3=[8.5],H4=[9.5,10.5]),
        H1_H3='No certified earlier native-label matched official snapshot: ZERO_MATURITY fallback; no fake two-day validation',
        H4='Fit new origin-prefix maturity with SAME frozen method; H2 scores do not select H4 hyperparameters or budget',
        controls=['REVERSED_MATURITY','RANDOM_RANK','EXPRESSION_ABUNDANCE','SHUFFLED_STAGE_MODEL'],
        control_budget=.10,control_selector='REWEIGHT',
        baseline_controls=['ZERO_SOURCE_EXPRESSION','FULL_TOPK_D3'],
        evaluation=dict(splits=['S1','S2'],seeds=[0,1,2],mmd_cells=2000,css_cells=1500,css_pairs=20000,
                        mmd_scales=[.25,.5,1,2,4],css_p=.5,evidence_class='DEV_NOT_BIOLOGICAL_REPLICATION'),
        local_gate='Only if M1/M2 mean DES,DCS nondecreasing, mean MMD,CSS decreasing and >=4/6 Pareto cells with directional forward evidence; no posthoc coefficient sweep',
        H4_materialization='Numerically valid nonidentity M1/M2, frozen source-only method; may remain EXPLORATORY despite failed historical promotion; no claim of gain',
        promotion='All six paired cells nondegrading; at least one strict distribution gain; independent source confounding still bars formal generalization claim',
        no_target_generation=True,hidden_E12_5_reads=0,official_calls=0,submissions=0,
        sources='Official historical native state annotations only; stage/file confounding unresolved, never equated with genuine embryo replication',
        storage=dict(logical=str(Y/'T1_V13_ALPHA_D3_LCMT'),physical=str(ROOT),reserve_GiB=3,
                     note='Continuation volume has ~10GiB free; old 10GiB floor prevents any output. Bounded new allocation preserves3GiB; no old files removed.'),
        authorization='Current V13 request expressly permits full fitting/scoring and admitted official E10.5 H4 origin; supersedes old Oct23 workspace defaults; no online submission'))
    dest=ROOT/'predictions/ALPHA_D3_E12_5_CHAMPION.h5ad'
    dest.symlink_to(CHAMP)
    assert sha(CHAMP)==CHAMP_SHA
    save(ROOT/'manifests/CHAMPION_FILE_FROZEN.json',dict(created=now(),file=str(CHAMP),SHA=CHAMP_SHA,
        expected_matrix_SHA=MATRIX_SHA,old_manifest=V10/'champion/GENERATION_SEAL.json',old_manifest_SHA=sha(V10/'champion/GENERATION_SEAL.json'),
        result=json.loads((V10/'champion/RESULT.json').read_text()),new_serialization=False))
    print('PROTOCOL_AND_CHAMPION_BYTES_FROZEN',flush=True)
if __name__=='__main__':command();main()

