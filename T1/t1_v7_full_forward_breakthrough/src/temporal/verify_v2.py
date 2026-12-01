"""One-batch A2 integrity, nested-causality and v1-pairing checks."""
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
import collections,csv,json,pathlib,resource
from temporal import fit as v1
from temporal.packet import load_packet

def read_csv(path):
    with pathlib.Path(path).open() as f:return list(csv.DictReader(f))

def main():
    resource.setrlimit(resource.RLIMIT_AS,(24*v1.GIB,24*v1.GIB))
    import numpy as np
    v1.np=np;run=v1.OUT/'run_v2';index_path=v1.OUT/'packet_index_v2.json'
    index=json.loads(index_path.read_text());assert len(index['packets'])==3
    packets={w:load_packet(w,'source_uncertainty_EB',index_path) for w in ('H1','H2','H3')}
    gates={c:json.loads((run/f'models/origin_{c:g}_gate.json').read_text()) for c in (8.5,9.5)}
    models={}
    for c in (8.5,9.5):
        with np.load(run/f'models/origin_{c:g}.npz',allow_pickle=False) as z:
            models[c]={k:z[k] for k in z.files if k.startswith('EB__')}
    rows=read_csv(run/'forecast_errors.csv');attrs=read_csv(run/'failure_attribution.csv')
    old_rows=read_csv(v1.OUT/'run_v1/forecast_errors.csv')
    outer=json.loads((run/'outer_gate_audit.json').read_text())
    inner={c:read_csv(run/f'calibration_origin_{c:g}.csv') for c in (8.5,9.5)}
    # Check immutable file digests outside the compute lock.
    for p in packets.values():
        s=p['seal'];c=s['origin']
        assert v1.sha(run/f'models/origin_{c:g}.npz')==s['checkpoint_sha256']
        assert v1.sha(s['gate_path'])==s['gate_sha256']
        assert v1.sha(s['reused_v1_checkpoint'])==s['reused_v1_checkpoint_sha256']
        assert v1.sha(run/'POLICY.json')==s['policy_sha256']
        assert v1.sha(v1.V7/'src/temporal/fit_v2.py')==s['input_provenance']['a2_code_sha256']
    key_fields=('cutoff','scheme','validation_source','specimen','state','origin','target')
    key=lambda r:tuple(r[k] for k in key_fields)
    old={(key(r),r['variant']):r for r in old_rows}
    mapping={'ZERO':'ZERO','v1_pooled_ridge':'pooled_ridge','v1_context_rank4':'context_rank4'}
    nested_checks=0;max_old_difference=0.;packet_checks=[]
    with v1.numeric_lock('A2_VERIFY_ONE_BATCH'):
        expected={'ZERO','v1_pooled_ridge','v1_context_rank4','source_uncertainty_EB'}
        grouped=collections.defaultdict(set)
        for r in rows:
            k=key(r);assert r['variant'] not in grouped[k];grouped[k].add(r['variant'])
            assert float(r['training_max_stage'])<=float(r['origin'])<float(r['target'])<=float(r['cutoff'])
            if r['gate_training_latest']:assert float(r['gate_training_latest'])<=float(r['origin'])
            assert r['outer_target_excluded_from_all_fits']=='True'
            if r['variant'] in mapping:
                before=old[(k,mapping[r['variant']])]
                d=abs(float(r['gene_mse'])-float(before['gene_mse']));max_old_difference=max(max_old_difference,d)
                assert d<1e-11
            else:assert 0<=float(r['effective_gate'])<=1
        assert len(rows)==992 and len(grouped)==248 and all(v==expected for v in grouped.values())
        for c,rr in inner.items():
            for r in rr:
                assert r['validation_study_excluded']=='True'
                assert r['source'] not in r['training_sources'].split(',')
                assert float(r['training_latest'])<=float(r['origin'])<float(r['target'])<=c
                nested_checks+=1
        for entry in outer:
            plan,g=entry['plan'],entry['gate']
            assert g['calibration_latest'] is None or g['calibration_latest']<=plan['origin']
            if plan['heldout']:assert plan['heldout'] not in g['calibration_source_names']
        for window,p in packets.items():
            c=float(p['origin']);model=models[c];mask=p['feature_mask'];d=p['delta_gene'];state=p['state_delta_gene']
            assert d.dtype==np.float32 and d.shape==(32285,) and mask.dtype==bool
            assert np.isfinite(d).all() and np.isfinite(state).all()
            assert np.array_equal(p['genes'],packets['H1']['genes'])
            assert not np.any(d[~mask]) and not np.any(state[:,~mask])
            assert np.all((p['effective_state_gate']>=0)&(p['effective_state_gate']<=p['state_gate']+1e-12))
            assert not np.any(p['state_gate'][p['source_calibration_support']<2])
            np.testing.assert_allclose(d,p['state_weights']@state,atol=5e-8,rtol=2e-6)
            unsupported=float(p['horizon'])>2*model['EB__horizon_max']
            assert not np.any(state[unsupported])
            if window=='H3':assert not np.any(d)
            packet_checks.append(dict(window=window,nonzero_genes=int(np.count_nonzero(d)),
                l2=float(np.linalg.norm(d)),measured_genes=int(mask.sum()),hash_status='PASS'))
        # Exact decomposition is a diagnostic consistency check, not a promotion test.
        max_decomp=max(abs(float(r['pooled_gene_mse'])-float(r['oracle_readout_mse'])-
            float(r['dynamics_mapped_mse'])-float(r['dynamics_readout_cross'])) for r in attrs)
        assert max_decomp<1e-10
        contrast_count=len(grouped)
    report=dict(status='PASS',iteration='A2',packets=packet_checks,error_rows=len(rows),
        paired_contrasts=contrast_count,old_metric_max_abs_difference=max_old_difference,
        attribution_decomposition_max_abs_error=max_decomp,inner_source_holdout_rows_checked=nested_checks,
        outer_gate_receipts_checked=len(outer),H3_exact_ZERO_confirmed=True,
        original_v1_index_sha256=v1.sha(v1.OUT/'packet_index.json'),
        v2_index_sha256=v1.sha(index_path),numeric_lock=str(v1.LOCK),target_scorer_read=False,official_calls=0)
    v1.save_json(run/'VERIFICATION.json',report)
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
