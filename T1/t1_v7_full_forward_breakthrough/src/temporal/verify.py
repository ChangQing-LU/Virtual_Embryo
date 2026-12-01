"""Check sealed packets and actual forward-error coverage under the shared lock."""
from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import argparse,collections,csv,fcntl,hashlib,json,pathlib,resource,shutil
from temporal.packet import load_packet,DEFAULT_INDEX,file_sha256

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index',type=pathlib.Path,default=DEFAULT_INDEX)
    parser.add_argument('--out',type=pathlib.Path,default=DEFAULT_INDEX.parent/'verification_run_v1.json')
    args=parser.parse_args()
    resource.setrlimit(resource.RLIMIT_AS,(24*1024**3,24*1024**3))
    import numpy as np
    index=json.loads(args.index.read_text()); run=pathlib.Path(index['run']);v7=DEFAULT_INDEX.parents[2]
    expected_variants={'pooled_ridge','context_rank4','ZERO','linear','half','time_shuffled'}
    entries=index['packets'];assert len(entries)==18
    expected={(w,n) for w in ('H1','H2','H3') for n in expected_variants}
    assert {(r['window'],r['variant']) for r in entries}==expected
    # File I/O and hashes occur outside the numerical critical section.
    packets={(w,n):load_packet(w,n,args.index) for w,n in sorted(expected)}
    errors_path=run/'forecast_errors.csv'
    with errors_path.open() as f: rows=list(csv.DictReader(f))
    with (run/'forecast_error_summary.csv').open() as f: summary=list(csv.DictReader(f))
    origins={}
    for origin in (8.5,9.5):
        provenance=json.loads((run/f'inputs/origin_{origin:g}.json').read_text())
        assert provenance['cutoff']==origin and provenance['latest_input_stage']<=origin
        assert provenance['input_count']==len(provenance['inputs'])
        assert sha_frozen(provenance)==provenance['frozen_sha256']
        path=next(p for p in provenance['inputs'] if p.endswith(f'OFFICIAL_E{origin:g}.npz'))
        with np.load(path,allow_pickle=False) as z:
            origins[origin]={k:z[k] for k in ('counts','cells','unknown_cells')}
    grouped=collections.defaultdict(set)
    for r in rows:
        assert float(r['training_max_stage'])<=float(r['origin'])<float(r['target'])<=float(r['cutoff'])
        assert r['all_future_stages_excluded']=='True' and r['readout_fit_prefix_only']=='True'
        assert r['development_reuse']=='True'
        if r['scheme']=='STUDY_HELDOUT_ROLLING':
            assert r['study_heldout_from_fit']=='True' and r['heldout_study']==r['validation_source']
        key=tuple(r[k] for k in ('cutoff','scheme','validation_source','specimen','state','origin','target'))
        assert r['variant'] not in grouped[key]
        grouped[key].add(r['variant'])
    assert grouped and all(v==expected_variants for v in grouped.values())
    checks=[];origin_report={}
    with (v7/'logs/numeric.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            reference=packets[('H1','ZERO')]['genes']
            for (window,name),p in packets.items():
                d=p['delta_gene'];m=p['feature_mask'];sg=p['state_delta_gene'];w=p['state_weights']
                assert d.dtype==np.float32 and m.dtype==bool and sg.shape==(9,32285)
                assert np.isfinite(d).all() and np.isfinite(sg).all()
                assert np.array_equal(p['genes'],reference)
                assert (d[~m]==0).all() and (sg[:,~m]==0).all()
                assert (sg[~p['state_supported']]==0).all()
                np.testing.assert_allclose(d,w@sg,atol=5e-8,rtol=2e-6)
                assert abs(w.sum()-1)<1e-12
                if name=='ZERO':assert not d.any() and not sg.any()
                checkpoint=run/f"models/origin_{p['seal']['origin']:g}.npz"
                assert file_sha256(checkpoint)==p['seal']['checkpoint_sha256']
                checks.append(dict(window=window,variant=name,measured_genes=int(m.sum()),
                    nonzero_genes=int(np.count_nonzero(d)),l2=float(np.linalg.norm(d)),
                    max_abs=float(np.max(np.abs(d))),sha256=p['seal']['packet_sha256']))
            for window in ('H1','H2','H3'):
                np.testing.assert_allclose(packets[(window,'half')]['delta_gene'],.5*packets[(window,'linear')]['delta_gene'],atol=1e-9)
            np.testing.assert_allclose(packets[('H3','linear')]['delta_gene'],2*packets[('H1','linear')]['delta_gene'],atol=1e-9)
            for origin,data in origins.items():
                origin_report[str(origin)]=dict(total_cells=int(data['cells']),unknown_cells=int(data['unknown_cells']),
                    known_marker_cells=int(data['counts'].sum()),
                    weights_conditioned_on_marker_known_cells=True)
            all_models_lose=all(float(r['mean_fold_gene_mse_ratio'])>1 for r in summary if r['variant'] in ('pooled_ridge','context_rank4'))
        finally:fcntl.flock(lock,fcntl.LOCK_UN)
    report=dict(status='PASS',packet_count=len(checks),forecast_error_rows=len(rows),
        cutoff_fold_specimen_state_contrasts=len(grouped),
        all_six_candidates_paired=True,packets=checks,origin_marker_coverage=origin_report,
        learned_models_lose_to_ZERO_in_every_aggregate=all_models_lose,
        target_arrays_read=False,official_calls=0,independent_development_evidence=False,biological_independence=False,
        errors_csv_sha256=file_sha256(errors_path),index_sha256=file_sha256(args.index),
        code_fit_sha256=file_sha256(v7/'src/temporal/fit.py'),numeric_lock=str(v7/'logs/numeric.lock'))
    dest=args.out.resolve()
    if not dest.is_relative_to(DEFAULT_INDEX.parent.resolve()):raise PermissionError('Verification output outside lane')
    if shutil.disk_usage(v7).free<10*1024**3:raise RuntimeError('Disk reserve')
    with dest.open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(dict(status='PASS',packet_count=len(checks),error_rows=len(rows),contrasts=len(grouped),
        all_models_lose_to_ZERO=all_models_lose,out=str(dest))))

def sha_frozen(provenance):
    return file_sha256(provenance['frozen_path'])

if __name__=='__main__':main()
