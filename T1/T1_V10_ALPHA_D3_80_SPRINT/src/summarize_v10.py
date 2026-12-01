"""Summarize completed receipts; never synthesize missing scores."""
from common import *
import collections,ast
def csvread(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def markdown_table(rows,fields):
    return '\n'.join(['|'+'|'.join(fields)+'|','|'+'|'.join(['---']*len(fields))+'|']+
        ['|'+'|'.join(str(r.get(k,'')) for k in fields)+'|' for r in rows])
def main():
    results=csvread(ROOT/'evidence/MULTIOBJECTIVE_RESULTS.csv');pairs=csvread(ROOT/'evidence/PAIRED_FOUR_METRICS.csv')
    count=collections.Counter(r['window'] for r in pairs);models=collections.Counter(r['window'] for r in results)
    champion=json.loads((ROOT/'champion/RESULT.json').read_text());fingerprints=json.loads((ROOT/'manifests/BASELINE_FINGERPRINTS.json').read_text())
    packets=[];check=[]
    for p in sorted((ROOT/'experiments').glob('*/*.npz')):
        j=p.with_suffix('.json')
        if not j.exists():continue
        meta=json.loads(j.read_text())
        if 'prediction_SHA' not in meta:continue
        assert sha(p)==meta['packet_SHA'];a=core.arrays(p);assert digest(a['prediction'])==meta['prediction_SHA']
        assert len(set(a['ids']))==len(a['ids'])==3000
        np.testing.assert_array_equal(a['ids'],np.sort(a['ids'],kind='stable'))
        iv=core.integrity(a['prediction'],a['ids']);packets.append(dict(window=meta['window'],candidate=meta['candidate'],
            matrix_SHA=meta['prediction_SHA'],packet_SHA=meta['packet_SHA'],identity_source=meta['source'],trace=meta['trace'],integrity=iv))
        check.append(dict(window=meta['window'],candidate=meta['candidate'],check='packet hash, matrix hash, canonical unique IDs, format',status='PASS'))
    # Validate all actual source-ID mappings, not just the helper's synthetic behavior.
    for window in ('H1','H2','H3'):
        U=unit(window)
        for p in (ROOT/'experiments'/window).glob('*.npz'):
            j=p.with_suffix('.json')
            if not j.exists() or 'prediction_SHA' not in json.loads(j.read_text()):continue
            a=core.arrays(p);np.testing.assert_array_equal(U['ids'][a['rows']],a['ids'])
        core.unit.cache_clear();core.official.cache_clear()
    # All records shown as EXACT_REUSED must bind the original reference, not just matrix.
    for p in (ROOT/'evidence/receipts').glob('*/*/*.json'):
        r=json.loads(p.read_text())
        if r.get('status')=='EXACT_REUSED':
            old=json.loads(Path(r['source_receipt']).read_text())
            assert old['target_reference_ID']==r['reference_SHA'] and old['window']==r['window']
            assert old['split']==r['split'] and old['eval_seed']==r['eval_seed']
            assert old['prediction_SHA']==r['prediction_SHA'] and old['N']==3000 and old['score_protocol']=='legacy'
    save(ROOT/'manifests/FINAL_PACKET_LINEAGE.json',packets)
    table(ROOT/'evidence/INTEGRITY_AND_LEAKAGE_CHECK.csv',check)
    newsealpath=ROOT/'manifests/H4_NEW_CANDIDATE_SEAL.json';newseal=json.loads(newsealpath.read_text()) if newsealpath.exists() else None
    newrisk=json.loads((ROOT/'evidence/H4_SOURCE_RISK_DETAIL.json').read_text()) if newseal else None
    if newseal:
        state_residuals=newseal['trace'].get('per_state',[])
        worst_constraint=max(state_residuals,key=lambda r:r['logmean_residual_L2']) if state_residuals else None
        assert sha(ROOT/'predictions'/(newseal['candidate']+'.h5ad'))==newseal['h5ad_SHA']
    strict=[r for r in results if r['status']=='GO_TECHNICAL_MECHANISM']
    strict_by_window={w:[r['candidate'] for r in strict if r['window']==w] for w in ('H1','H2','H3')}
    de_rows=csvread(ROOT/'evidence/STRICT_DE_DEFINITION_CHECK.csv')
    de_summaries=[r for r in de_rows if r['row_type']=='SUMMARY']
    bh_proofs=csvread(ROOT/'evidence/DE_BH_SUFFICIENT_PROOF.csv')
    ot_gate=any(r['window']=='H2' and r['candidate'] in ('STRATIFIED','COVERAGE','MODULE_SELECT','MOMENT_SELECT') and
        r['distribution_mean_gain']=='True' and r['direction_mean_protected']=='True' for r in results)
    assert not ot_gate,'If OT gate passed, finish the predeclared real OT comparison before finalizing'
    controls=[r for r in results if r['window']=='H2' and r['candidate'] in ('BASE','BLOCK_COV','MODULE_MEMBERSHIP_CONTROL','SHUFFLED_MODULE','SHUFFLED_STATE','MODULE_VAR','ABUNDANCE_ONLY','NO_D3_COV')]
    table(ROOT/'evidence/NEGATIVE_CONTROLS.csv',controls)
    baseline_rows=[]
    for window in ('H1','H2','H3'):
        for name in ('FULL','TOPK','TRI3','ALPHA_D3'):
            for p in sorted((V8/'evidence/receipts'/window/name).glob('*.json')):
                z=json.loads(p.read_text())
                baseline_rows.append(dict(window=window,candidate=name,split=z['split'],eval_seed=z['eval_seed'],DES=z['DES'],DCS=z['DCS'],MMD=z['MMD2'],CSS=z['CSS'],source_receipt=str(p),status='HISTORICAL_REFERENCE_NOT_RERUN',prediction_SHA=z['prediction_SHA']))
    table(ROOT/'evidence/BASELINE_REFERENCE_METRICS.csv',baseline_rows)
    # Merge only like-for-like diagnostic tables; retain original per-window rows.
    for stem in ('CSS_VARIogram_ANALYSIS','MMD_ERROR_DECOMPOSITION','SOURCE_PCA_PROXIES','MMD_ORACLE_DIAGNOSTIC'):
        allrows=[]
        for p in sorted((ROOT/'evidence').glob(stem+'_H*.csv')):allrows.extend(csvread(p))
        table(ROOT/'evidence'/(stem+'.csv'),allrows)
    h2={r['candidate']:r for r in results if r['window']=='H2'}
    rank=[dict(category='CHAMPION',model='ALPHA_L1_D3_H4_EXPLORATORY',official_headline=72.7578,
        status='RETAIN',reason='Existing actual official receipt; immutable file verified')]
    if newseal:rank.append(dict(category='BEST_NEW_DISTRIBUTION_EXPLORATORY',model=newseal['candidate'],official_headline='',
        status='EXPLORATORY_NOT_PROMOTED',reason='Historical distribution tradeoff only; direction penalty and no independent two-day dependency evidence'))
    rank.extend([dict(category='FINAL_SUBMISSION_READY',model='',official_headline='',status='NO_NEW_MODEL_APPROVED',
        reason='No new candidate passes full evidence/eligibility gate; no official submission'),
        dict(category='OT_REAL_DATA',model='STATE_CONDITIONED_OT',official_headline='',status='NOT_RUN_GATE_NOT_MET',
        reason='Representative selectors failed predeclared simultaneous direction/distribution protection; 38 synthetic correctness checks executed'),
        dict(category='CROSS_MODULE_COMBINATION',model='',official_headline='',status='NOT_RUN_GATE_NOT_MET',
        reason='Two independently beneficial mechanisms not established; no output stacking')])
    table(ROOT/'evidence/FINAL_MODEL_RANKING.csv',rank)
    decisions=[dict(gate='Champion integrity',status='GO',reason='Exact H5AD and matrix hashes, source IDs, source-only D3 reconstruction verified'),
        dict(gate='Numerical mechanisms',status='GO_CORRECTNESS_ONLY',reason='Real matrices generated; support, finite nonnegative float32, CP10K and hashes checked'),
        dict(gate='Independent biological transfer',status='NOT_IDENTIFIABLE',reason='Early source has no verified embryo/litter IDs; technical splits not biology'),
        dict(gate='Strict four-metric technical gate',status='NO_GO' if not strict else 'WINDOW_SPECIFIC_GO_ONLY',reason=f'Passed per window: {strict_by_window}; H1 local gains do not establish H2/H3 transfer or E12.5 proof'),
        dict(gate='Replace official champion',status='NO_GO',reason='No H2/H3 four-metric winner and no independent H4 target evidence'),
        dict(gate='H1/H3 nontrivial temporal D3',status='NOT_IDENTIFIABLE',reason='No legal earlier official stage; selection transfer evaluated, no nontrivial second-order history'),
        dict(gate='New H4 artifact',status='EXPLORATORY' if newseal else 'NOT_RUN',reason=newseal['candidate'] if newseal else 'No valid distribution mechanism'),
        dict(gate='Official 80',status='NOT_TESTED',reason='New candidates unsubmitted; champion remains official72.7578'),
        dict(gate='Agent-track autonomous eligibility',status='NOT_CERTIFIED',reason='Multi-round human interaction; do not reconstruct a pristine lock-to-prediction history'),
        dict(gate='Official submission',status='NOT_RUN',reason='User forbids automatic scoring/submission; latest authenticated alternate quota snapshot2/2')]
    table(ROOT/'evidence/FINAL_DECISION_MATRIX.csv',decisions)
    scope=dict(official_submissions=0,official_authenticated_calls=0,public_rule_and_phase_reads_only=True,hidden_E12_5_read=False,
        champion_H5AD_SHA=sha(ROOT/'champion/ALPHA_L1_D3_H4_EXPLORATORY.h5ad'),
        champion_matrix_SHA='ccf0c4721c43c85e9149184330e01049bdd3871945d1b6ef0066a521d7e1b3b4',
        historical_scoring_cells=len(pairs),candidate_matrix_counts=dict(models),strict_winners_by_window=strict_by_window,
        actual_DE_set_checks={r['window']+'_'+r['split']:r['status'] for r in de_summaries},
        refined_BH_DE_set_proofs={r['window']+'_'+r['split']:r['status'] for r in bh_proofs},
        truly_independent_biological_validation_units='UNKNOWN',OT_real_data_status='NOT_RUN_GATE_NOT_MET',
        external_future_expression_added=False,source_inputs='Official E8.5/E9.5; released official E10.5 only at H4 origin or historical evaluation; inherited disclosed E14.5 endpoint parameters',
        oracle_diagnostics='Historical latent error decomposition only, never training or a saved prediction',
        public_rule_snapshot_SHA=sha(ROOT/'evidence/rules.public.txt'),
        account_quota='Latest existing authenticated 2026-11-23 receipt2/2; no fresh credential query in V10',
        phase=json.loads((ROOT/'evidence/phase.public.txt').read_text()),
        version_corrections='Original locks preserved; redteam corrective code manifest records packet alignment/reuse/control fixes')
    save(ROOT/'manifests/DATA_AND_EXECUTION_SCOPE.json',scope)
    for p in (ROOT/'src').glob('*.py'):ast.parse(p.read_text())
    display=[]
    for name in ('BASE','HIERARCHICAL','STRATIFIED','COVERAGE','MODULE_SELECT','MODULE_VAR','BLOCK_COV','BALANCED_BLOCK','MARGINAL_COPULA','MOMENT_SELECT','TANGENT_DEPENDENCY','MODULE_MEMBERSHIP_CONTROL'):
        if name not in h2:continue
        r=h2[name];display.append(dict(candidate=name,DES=f"{float(r['DES_mean']):.8f}",DCS=f"{float(r['DCS_mean']):.8f}",MMD2=f"{float(r['MMD_mean']):.8f}",CSS=f"{float(r['CSS_mean']):.8f}",Pareto=r['Pareto_cells']+'/'+r['evaluation_cells']))
    temporal_display=[dict(window=r['window'],candidate=r['candidate'],DES=f"{float(r['DES_mean']):.8f}",
        DCS=f"{float(r['DCS_mean']):.8f}",MMD2=f"{float(r['MMD_mean']):.8f}",CSS=f"{float(r['CSS_mean']):.8f}",
        Pareto=r['Pareto_cells']+'/'+r['evaluation_cells']) for r in results if r['window'] in ('H1','H3')]
    md=['# V10 ALPHA_D3 80 sprint — measured result','',
        '**Retain the official 72.7578 champion. No new official test was made, and no 80-point claim is supported.**','',
        f'Executed {len(packets)} historical prediction packets across H1/H2/H3 and {len(pairs)} four-metric scoring cells. These are candidate/technical cells, not independent animals. Statistical models were source-only PCA16 representations (3 origins/window fits, H1/H3 both use E8.5), parent×module rank2 fits, a proper shuffled-membership refit, and source-conditioned transforms. Frozen D3 was reused; no large foundation model was retrained.',
        '', '## H2 actual raw offline results','',markdown_table(display,['candidate','DES','DCS','MMD2','CSS','Pareto']),
        '', 'All values are the frozen historical research protocol, averaged over two cell splits and three technical RNG seeds. DES/DCS higher is better; raw MMD2/CSS lower is better. The table is not hidden E12.5 performance and cannot be converted to official skill.',
        '', '## What changed and why it did not promote','',
        'The champion uses ALPHA_L1 lambda1 on E10.5 source composition with count-weighted H4 endpoint alpha, the original NaN→0 zscore convention, original capacity quotas, frozen FULL C1 within-state top-k, and source-only E9.5/E10.5 D3. ALPHA3 was never substituted. Its 3000×32285 matrix, exact 3000 source IDs and H5AD were copied read-only with the original generation code/parameters.',
        'FULL and V8_D3 share all 3000 source IDs. V8_D3 and ALPHA_D3 share708; fine-quota L1=.114 and parent-quota L1=.1026667. Selection identities, composition and D3 realization all change, so the official +1.6717 cannot be attributed solely to alpha.',
        'In H2, stratified/diverse/coverage selection broadened support at fixed quotas but moved away from the useful directional expression distribution. H1 local successes below show this result is window-specific. The hierarchical fine-state trend preserved parent totals yet harmed DCS. The support-only branch reproduced the baseline exactly and adds no information.',
        'A source-only PCA/module fit extended editing to4000 additional genes outside original D3 panel; the first H2 fit has48 parent×module blocks. Diagonal/low-rank covariance updates did not jointly improve the four metrics. The original SHUFFLED_MODULE is a parameter-coordinate stress permutation, not a valid clean membership control; a genuine shuffled-membership source refit was therefore run separately.',
        'The properly refitted membership control also failed strict promotion. Relative to it, the true module fit changed average H2 MMD2 by only -0.00001982 and CSS by -0.00000107. This small development advantage is insufficient to establish an independently predictive biological module mechanism.',
        'BALANCED_BLOCK improved average H2 DCS/MMD/CSS but lost DES. Its48 alternating projections failed to enforce original logmeans (recorded pseudobulk drift L2=.1830944); it is explicitly not a successful mean-preservation model. MARGINAL_COPULA preserves marginal values before mass closure, not afterward.',
        'The final tangent dependency control constrains source logmeans and first-order row count mass, then selects its numerical step using source-only finite-error checks. It preserved DES and nearly fixed DCS but did not establish CSS improvement. Its nonzero final CP10K error and unresolved float32-mean residuals are logged; no exact mass/mean claim is inferred from the linear constraints.',
        '', '## Temporal evidence and independence','',
        markdown_table(temporal_display,['window','candidate','DES','DCS','MMD2','CSS','Pareto']), '',
        'H1 has two actual window-specific successes: MODULE_SELECT and STRATIFIED each improved all four metrics in6/6 technical cells. They did not pass the corresponding H2/H3 transfer gate. This is a measured early-window selection result, not a general temporal breakthrough or grounds to replace the champion.',
        'H1 and H3 were actually run with their own origin-only selection weights/representations and unchanged algorithms. No earlier official stage is available at E8.5, so D3 has no nontrivial temporal fit there. Results assess selection transfer, not two-day covariance prediction. Early source files lack verified donor/embryo/litter identities. Neither repeated technical seeds nor source-cell deletion can create independent biological evidence.',
        'H2 has undergone adaptive multi-round development. Round2 and the numerical tangent control followed visible development results and are not independent confirmation. No thresholds were loosened. OT passed38 small synthetic checks but the real-data OT gate did not pass; it is NOT_RUN, not a failed large-sample experiment. No cross-module output stacking was attempted without independently beneficial modules.',
        '', '## Scoring and diagnostics','',
        'CSS is E|Xi-Xj|^.5 on random ordered gene-pair draws with self-pairs dropped, not correlation-matrix MSE. The public snapshot/adapter small synthetic formulas matched within2.78e-17. DCS partials out reference-expression rank. Frozen historical caches use a held-out target half, randomized target PCA30 and effect-floor DE sets; they are offline research and not certification of the server evaluator. The separate MWU/Bonferroni check reports whether effect-only DE matches the full definition on each actual historical split.',
        'Actual MWU/Bonferroni DE-set verification: '+ '; '.join(r['window']+'/'+r['split']+': '+r['status'] for r in de_summaries)+'. This narrows the DE-set limitation only; it does not certify server PCA/sampling/calibration parity.',
        'H3 did not satisfy the stronger Bonferroni sufficient bound; this is not BH failure. A separate, valid full-G BH sufficient proof uses max(effect p) <= .05*number(effect genes)/32285 and the exact observed effect-set match. Refined actual proof: '+ '; '.join(r['window']+'/'+r['split']+': '+r['status'] for r in bh_proofs)+'. The original negative sufficient-check records remain untouched.',
        'All H1/H2/H3 candidates have five-scale MMD and variogram errors. Training-origin PCA8/PCA16 and legal-past PCA16 (where available) provide separately labeled source-fitted proxies. Historical parent-conditional centroid/variance errors and composition-only/centroid-only oracle diagnostics localize error; the latter are never saved as candidates or used to generate H4.',
        'Full-transcriptome variogram pair strata quantify D3 panel-inside/cross/outside, extra-panel reach, source-expression strata and source-fitted module memberships. CSS/MMD differences across these terms need not be additive.',
        'The H2 source-PCA16 shared-support diagnostic is especially informative: predicted MMD2=.03855998, oracle composition-only=.03517460, oracle within-parent centroid-only=.01268894 (target sampling retains98.35% shared support). These are historical diagnostic interventions, not learned predictions, are not additive, and never enter H4 generation. They suggest within-lineage expression location has a larger unresolved contribution than composition alone.',
        '', '## H4 artifact and decision','']
    if newseal:
        md.extend([f"Generated and read back **{newseal['candidate']}**. SHA256 `{newseal['h5ad_SHA']}`. It preserves the champion quota and source IDs; changes are exclusively source-trained extra-panel structure. This is an exploratory distribution tradeoff, not a promoted or officially tested model.",
            f"Material extrapolation risk: H4 mean drift L2={newrisk['pseudobulk_shift_vs_champion_L2']:.5f} exceeds the H2 .18309 development value. Largest fine-state logmean constraint residual: {worst_constraint}. Alternating multiplicative logmean and count-mass normalizations are not a convergent projection solver and did not achieve mean preservation, even though the original matrix is feasible. This numerical/extrapolation risk independently blocks submission readiness. The legacy integrity field named unique_donors counts unique source cell IDs, not biological donors; independent embryo/litter counts remain unknown.",
            '', 'Measured source-side risk:', '', '```json',json.dumps(newrisk,ensure_ascii=False,indent=2),'```'])
    else:
        generation_record=ROOT/'evidence/H4_GENERATION_DECISION.json'
        if generation_record.exists():
            md.append('No new H4 artifact generated. Actual recorded generation decision: '+generation_record.read_text())
        else:
            md.append('No H4 generation seal or completed generation-decision record exists. H4 generation is NOT_RUN_OR_INCOMPLETE; absence is not evidence of mechanism failure.')
    md.extend(['',markdown_table(rank,['category','model','status','reason']),'',
        'No new model is approved as FINAL_SUBMISSION_READY. The 72.7578 champion is intact. Latest authenticated alternate-account quota snapshot is2/2 for the whole P3 board, not a daily reset; V10 uses no keys, submits nothing and does not nominate. Public current phase close is2026-11-26 12:00UTC (2026-11-25 23:59AoE). Ordinary account/team rules and any special collaboration category must be established before further official action.',
        'Agent-track eligibility is not certified: these are real multi-round development records with human interaction. A scored receipt does not certify an untouched autonomous lock-to-prediction run. Any future autonomous entry must start from a genuinely new fixed configuration and preserve its actual trajectory; historical records must not be reconstructed to fit.',
        '', '## Highest-value next step','',
        'Predict the future within-lineage expression center using admitted matched time series with verified independent embryos; test this before further covariance expansion. The historical source-PCA intervention shows a much larger centroid opportunity than composition-only correction. This is a state-conditioned program problem, not permission to repeat global mean-vector shifts. Preserve the successful composition/selection/D3 champion while evaluating which within-state programs predict real future centers across independent samples.',
        '', '## Reproduction and evidence','',
        'Use reproduce.sh verify to check every recorded artifact; reproduce.sh fresh NEW_DIRECTORY re-executes numerical generation/evaluation in an empty directory with the same read-only historical sources. Commands and exit codes are retained in manifests/PIPELINE_COMMANDS.jsonl; original stdout/stderr and all failed/negative controls remain. No H4 target scoring path exists.',
        'The full fresh replay command is provided, with Python/shell syntax checked; a second full replay was not run solely to duplicate these computations. Original and continued-run command receipts remain separate and are not a reconstructed agent trajectory. Actual fitted work includes four PCA fits at three distinct origin stages (H1/H3 both refit the same E8.5 pool), H248-block moments, shuffled-membership H2 moments, H480-block moments, and one technical 90%-origin-source refit. These are statistical fits and controls, not27 independently trained neural models.',
        f'Physical storage: {ROOT}; workspace link: {Y}/T1_V10_ALPHA_D3_80_SPRINT. At least10GiB physical-volume reserve is enforced. Original project outputs and champion were not overwritten.'])
    (ROOT/'MASTER_REPORT.md').write_text('\n'.join(md)+'\n')
    final=['# Final decision','', '**CHAMPION retained: ALPHA_D3 E12.5, official72.7578.**','',
        f'Actual work: {len(packets)} historical prediction packets, {len(pairs)} paired four-metric cells, source-fitted representations/module models, actual negative controls, H1/H3 transfer and full-gene variogram diagnostics. No new official scores.',
        '',markdown_table(decisions,['gate','status','reason']),'']
    if newseal:final.extend([f"Best new distribution-only exploratory artifact: {newseal['candidate']}; official score unknown. It is not a strict four-metric winner and cannot replace the champion.",f"SHA256: {newseal['h5ad_SHA']}."])
    final.append('80 points not achieved or measured in V10. Do not submit automatically. No hidden E12.5 data read.')
    (ROOT/'FINAL_DECISION.md').write_text('\n'.join(final)+'\n')
    files={str(p.relative_to(ROOT)):sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file() and p.name not in ('numeric.lock','ARTIFACT_SHA256.json')}
    save(ROOT/'ARTIFACT_SHA256.json',files)
    print('FINALIZED',len(files),'artifacts',models,count,'strict',len(strict),'new_H4',newseal['candidate'] if newseal else None,flush=True)
if __name__=='__main__':
    with lock():main()
