"""Bounded real H2 fit, held-out source diagnostic, and sealed candidates."""
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import sys, json, time, hashlib, resource, gc
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core
import numpy as np
from distribution.transport import fit, generate, _dense

OUT = core.ROOT / 'experiments/D_distribution'


def sha(p):
    return core.sha(p)


def realization(model, x, labels, outputs):
    """Compare achieved constraints with the exact pre-projection intention."""
    f, b = model['features'], model['basis']
    source = _dense(x[:, f])
    rows = []
    for state in sorted(set(labels)):
        rr = np.flatnonzero(labels == state)
        if len(rr) < 8:
            continue
        key = model['mapping'].get(state, 'parent:' + core.parent_of(state))
        if key not in model['groups']:
            continue
        g = model['groups'][key]
        a = source[rr]
        residual = a - g['mu']
        for variant in ('D1','D2'):
            if variant == 'D1':
                intended = g['mu'] + g['drift'] + residual * g['ratio']
            else:
                z = residual / g['sd']
                projected = z @ b.T
                intended = g['mu'] + g['drift'] + (z + (projected @ g['transport'].T - projected) @ b) * g['sd'] * g['ratio']
            mi, vi = intended.mean(0), intended.var(0, ddof=1)
            ci = np.cov(((intended-g['mu']) / g['sd']) @ b.T, rowvar=False)
            for name, pred in (('IDENTITY', outputs['IDENTITY']), (variant, outputs[variant])):
                y = pred[np.ix_(rr, f)].astype(float)
                ma, va = y.mean(0), y.var(0, ddof=1)
                ca = np.cov(((y-g['mu']) / g['sd']) @ b.T, rowvar=False)
                rows.append(dict(state=state, cells=len(rr), intended_variant=variant, candidate=name,
                    mean_RMSE_to_unprojected_intention=float(np.sqrt(np.mean((ma-mi)**2))),
                    variance_relative_error_to_unprojected_intention=float(np.linalg.norm(va-vi)/max(np.linalg.norm(vi),1e-12)),
                    rank8_covariance_relative_error_to_unprojected_intention=float(np.linalg.norm(ca-ci)/max(np.linalg.norm(ci),1e-12)),
                    realized_mean_change_L2=float(np.linalg.norm(ma-a.mean(0))),
                    intended_mean_change_L2=float(np.linalg.norm(mi-a.mean(0))),
                    realized_variance_change_L2=float(np.linalg.norm(va-a.var(0,ddof=1))),
                    realized_program_covariance_change_L2=float(np.linalg.norm(ca-np.cov(((a-g['mu'])/g['sd'])@b.T,rowvar=False))),
                    interpretation='Source holdout realization only; not future prediction quality or biological replication'))
    return rows


def checkpoint(model, filename):
    arrays = {k:model[k] for k in ('features','basis','center','scale','training_rows')}
    meta = {k:model[k] for k in ('window','origin','past','mapping','bindings','feature_sha256','training_ids_sha256','policy','seed')}
    meta['groups'] = {}
    for i,(key,g) in enumerate(model['groups'].items()):
        meta['groups'][key] = dict(index=i, **{k:v for k,v in g.items() if not isinstance(v,np.ndarray)})
        for k,v in g.items():
            if isinstance(v,np.ndarray):
                arrays[f'g{i}_{k}'] = v
    core.npz_out(OUT / (filename+'.npz'), **arrays)
    core.json_out(OUT / (filename+'.json'), meta)


def main():
    start = time.monotonic()
    print('WAITING_SHARED_V7_NUMERIC_LOCK', flush=True)
    with core.numeric_lock():
        print('LOCK_ACQUIRED_SOURCE_ONLY_H2_FIT', flush=True)
        x, labels, ids, binding = core.official(9.5)
        labels, ids = np.asarray(labels,str), np.asarray(ids,str)
        # A deterministic cell-ID split is training-side development evidence;
        # no unsupported claim of independent embryos is made.
        bucket = np.asarray([int(hashlib.sha256(s.encode()).hexdigest()[:8],16)%5 for s in ids])
        train = np.flatnonzero(bucket != 0)
        held = np.flatnonzero(bucket == 0)
        rng = np.random.default_rng(771)
        if len(held)>768:
            held = np.sort(rng.choice(held,768,replace=False))
        frozen = fit('H2', training_rows=train)
        print('HELDOUT_FIT_COMPLETE', len(train),len(held),len(frozen['groups']), flush=True)
        src = dict(x=x[held], labels=labels[held])
        diagnostic_outputs, diagnostic_traces = {}, {}
        for mode in ('IDENTITY','D1','D2'):
            diagnostic_outputs[mode], diagnostic_traces[mode] = generate('H2',src,seed=0,variant=mode,model=frozen)
        diagnostic_rows = realization(frozen,x[held],labels[held],diagnostic_outputs)
        # Verify exact unchanged rest and zero support beyond library anchors.
        f = frozen['features']; rest = np.ones(32285,bool);rest[f]=False
        baseline = diagnostic_outputs['IDENTITY']
        checks = {}
        for mode in ('D1','D2'):
            pred = diagnostic_outputs[mode]
            checks[mode] = dict(rest_bitwise_equal=bool(np.array_equal(pred[:,rest],baseline[:,rest])),
                zero_support_equal=bool(np.array_equal(pred==0,baseline==0)),
                finite_nonnegative=bool(np.isfinite(pred).all() and (pred>=0).all()),
                changed_elements=int(np.count_nonzero(pred!=baseline)),
                selected_RMS_change=float(np.sqrt(np.mean((pred[:,f]-baseline[:,f])**2))),
                CP10K_max_abs_error=diagnostic_traces[mode]['CP10K_max_abs_error'])
            assert checks[mode]['rest_bitwise_equal'] and checks[mode]['zero_support_equal']
            assert checks[mode]['changed_elements'] > 0
        summary = dict(status='EXECUTED_NEW_REAL_H2_FIT_AND_SOURCE_HOLDOUT_DIAGNOSTIC',
            diagnostic_cutoff=9.5, histories=[8.5,9.5], future_target_access=False,
            training_cells=len(train), heldout_cells=len(held), checks=checks,
            data_bindings=frozen['bindings'], policy=frozen['policy'],
            biological_independence='UNVERIFIED; cell holdout from same development source, not embryo holdout',
            scoring_improvement=None, scoring_reason='Only main scores sealed predictions after publication; no evaluator imported',
            caveat='Covariance and moments are constrained by fixed zero support and selected-panel mass conservation; compare realization CSV, not future accuracy')
        del diagnostic_outputs,baseline,pred
        gc.collect()
    print('LOCK_RELEASED_WRITING_DIAGNOSTIC',flush=True)
    checkpoint(frozen,'H2_HELDOUT_FIT')
    core.table(OUT/'H2_MOMENT_COVARIANCE_REALIZATION.csv',diagnostic_rows)
    core.json_out(OUT/'H2_DIAGNOSTIC.json',summary)
    del frozen
    with core.numeric_lock():
        print('LOCK_ACQUIRED_FULL_SOURCE_FIT',flush=True)
        model = fit('H2')
        unit = core.unit('H2',0)
        rows = np.asarray(unit['rows_F'],np.int64)
        selected_ids,selected_labels = ids[rows],labels[rows]
        source = dict(x=x[rows], labels=selected_labels)
        print('PRODUCTION_FIT_COMPLETE',len(rows),flush=True)
    checkpoint(model,'H2_FULL_SOURCE_FIT')
    ready=[]
    for variant,mode in (('D_IDENTITY','IDENTITY'),('D1_DIAGONAL','D1'),('D2_LOWRANK','D2')):
        with core.numeric_lock():
            prediction,trace = generate('H2',source,seed=0,variant=mode,model=model)
            trace['integrity'] = core.integrity(prediction,selected_ids)
            trace['selected_rows_sha256'] = hashlib.sha256(rows.tobytes()).hexdigest()
        path=OUT/f'H2_{variant}.npz'
        core.npz_out(path,prediction=prediction,rows=rows,ids=selected_ids,labels=selected_labels)
        core.json_out(OUT/f'H2_{variant}_TRACE.json',trace)
        packet=dict(variant=variant,window='H2',donor=0,filepath=str(path),prediction_field='prediction',
            rows_field='rows',ids_field='ids',labels_field='labels',sha256=sha(path),status='SEALED_READY_FOR_MAIN')
        core.json_out(OUT/f'H2_{variant}.seal.json',packet)
        ready.append(packet)
        del prediction
        gc.collect()
        print('SEALED',variant,str(path),flush=True)
    summary.update(wall_seconds=time.monotonic()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    core.json_out(OUT/'PACKET_INDEX_READY.json',dict(schema='v7-distribution-packet-index-v1',
        status='SEALED_READY_FOR_MAIN',packets=ready,diagnostic='H2_DIAGNOSTIC.json',
        realization='H2_MOMENT_COVARIANCE_REALIZATION.csv',summary=summary,
        code_SHA256={str(p.relative_to(core.ROOT)):sha(p) for p in Path(__file__).parent.glob('*.py')}))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
