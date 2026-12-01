"""Fixed-capacity, state-partially-pooled temporal dynamics on certified moments.

Uses only FULL early-head training inputs admitted by each origin's FROZEN.
No old training modules, target statistics, evaluator, raw expression or network.
"""
from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse, collections, contextlib, csv, fcntl, hashlib, json, pathlib, resource, shutil, time

V7 = pathlib.Path(__file__).resolve().parents[2]
YULU = V7.parent
EARLY = YULU/'t1_forecast_joint_upgrade/independent_upgrade/models/EARLY_MULTI_FORWARD'
OUT = V7/'experiments/A_temporal'
LOCK = V7/'logs/numeric.lock'
SOURCES = ('ExtendedMouseAtlas','OFFICIAL_PAST','GSE280543','GSE205117')
MODELS = ('pooled_ridge','context_rank4')
VARIANTS = MODELS + ('ZERO','linear','half','time_shuffled')
GIB = 1024**3
np = None

def sha(path):
    with pathlib.Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def guard_output(path, expected=0):
    path = pathlib.Path(path).resolve()
    if not path.is_relative_to(OUT.resolve()):
        raise PermissionError(f'Output outside temporal experiment lane: {path}')
    if shutil.disk_usage(V7).free - expected < 10*GIB:
        raise RuntimeError('10 GiB disk reserve would be crossed')
    path.parent.mkdir(parents=True,exist_ok=True)
    return path

def save_json(path, obj, replace=False):
    path = guard_output(path)
    with path.open('w' if replace else 'x') as f:
        json.dump(obj,f,indent=2,allow_nan=False)

def save_npz(path, payload):
    path = guard_output(path,sum(v.nbytes for v in payload.values() if hasattr(v,'nbytes')))
    with path.open('xb') as f:
        np.savez_compressed(f,**payload)

@contextlib.contextmanager
def numeric_lock(label):
    LOCK.parent.mkdir(parents=True,exist_ok=True)
    with LOCK.open('a+') as lock:
        start = time.monotonic()
        print(json.dumps({'event':'WAIT_NUMERIC_LOCK','phase':label}),flush=True)
        fcntl.flock(lock,fcntl.LOCK_EX)
        acquired = time.monotonic()
        print(json.dumps({'event':'ACQUIRED_NUMERIC_LOCK','phase':label,'wait_seconds':round(acquired-start,3)}),flush=True)
        try:
            yield
        finally:
            fcntl.flock(lock,fcntl.LOCK_UN)
            print(json.dumps({'event':'RELEASED_NUMERIC_LOCK','phase':label,'compute_seconds':round(time.monotonic()-acquired,3)}),flush=True)

def load_inputs(cutoff):
    """Only read allowlisted moments at or before this invocation's origin."""
    frozen_path = EARLY/f'models/early_organogenesis/cutoff_{cutoff:g}/FROZEN.json'
    frozen = json.loads(frozen_path.read_text())
    plan_path = EARLY/'data/RAW_INPUT_PLAN.json'
    plan = json.loads(plan_path.read_text())['records']
    inputs, records = {}, []
    for r in plan:
        if r['source'] not in SOURCES or float(r['stage']) > min(cutoff,9.5):
            continue
        meta_path = EARLY/'data/TRAINING_STATISTICS_FULL'/f"{r['gsm']}.json"
        if not meta_path.exists():
            continue
        m = json.loads(meta_path.read_text())
        if m['source'] != r['source'] or float(m['stage']) != float(r['stage']):
            raise ValueError('Plan/statistics metadata mismatch')
        p = pathlib.Path(m['path'])
        if str(p) not in frozen['training_inputs'] or frozen['training_inputs'][str(p)] != m['sha256']:
            raise PermissionError('Input not certified by cutoff FROZEN')
        digest = sha(p)
        if digest != m['sha256']:
            raise ValueError(f'Input hash mismatch: {p}')
        with np.load(p,allow_pickle=False) as z:
            d = {k:z[k] for k in ('program','mean','counts','observed','genes','lineages','stage','source','sample')}
        records.append(dict(meta=m, arrays=d, metadata_sha256=sha(meta_path)))
        inputs[str(p)] = digest
    if not records:
        raise RuntimeError('No certified legal early statistics')
    provenance = dict(cutoff=cutoff,latest_input_stage=max(float(r['meta']['stage']) for r in records),
        inputs=inputs,input_count=len(records),frozen_path=str(frozen_path),frozen_sha256=sha(frozen_path),
        input_plan_sha256=sha(plan_path),input_policy='source in certified early SOURCES and stage<=origin; maximum external stage9.5',
        code_sha256=sha(__file__),target_scorer_imported=False,target_arrays_read=False,official_calls=0,
        development_independent=False,biologically_independent=False,
        independence_limit='Reused development datasets; atlas embryo identity unresolved; GSE205117 capture/sample independence unresolved; no longitudinal pairing.')
    return records,provenance

def make_groups(records):
    genes=records[0]['arrays']['genes']; names=records[0]['arrays']['lineages']
    if len(genes)!=32285:
        raise ValueError('Expected official 32285-gene panel')
    buckets=collections.defaultdict(list)
    for r in records:
        a,m=r['arrays'],r['meta']
        if not np.array_equal(a['genes'],genes) or not np.array_equal(a['lineages'],names):
            raise ValueError('Cross-basis/panel alignment forbidden')
        if float(a['stage'])!=float(m['stage']) or str(a['source'])!=m['source']:
            raise ValueError('Array metadata mismatch')
        for s,n in enumerate(a['counts']):
            if n>=30:
                buckets[(m['source'],s,float(m['stage']))].append((r,s))
    groups={}
    for key, vals in buckets.items():
        # Equal-specimen/capture averages; cell counts never inflate sample N.
        groups[key]=dict(source=key[0],state=key[1],t=key[2],
            p=np.mean([r['arrays']['program'][s] for r,s in vals],axis=0),
            g=np.mean([r['arrays']['mean'][s] for r,s in vals],axis=0),
            mask=np.logical_and.reduce([r['arrays']['observed'] for r,s in vals]),
            ids=[r['meta']['gsm'] for r,s in vals],
            samples=[dict(id=r['meta']['gsm'],p=r['arrays']['program'][s],g=r['arrays']['mean'][s],mask=r['arrays']['observed']) for r,s in vals])
    return groups,genes,names

def series(groups):
    out=collections.defaultdict(list)
    for k,v in groups.items():
        out[(k[0],k[1])].append(v)
    return {key:sorted(vals,key=lambda v:v['t']) for key,vals in out.items()}

def transitions(groups, shuffled=False):
    rows=[]; rng=np.random.default_rng(712311)
    for (source,state),seq in sorted(series(groups).items()):
        if shuffled:
            perm=rng.permutation(len(seq))
            seq=[dict(seq[int(j)],t=old['t']) for old,j in zip(seq,perm)]
        for j in range(1,len(seq)-1):
            a,b,c=seq[j-1:j+2]
            v=(b['p']-a['p'])/(b['t']-a['t'])
            rows.append(dict(v=v,context=b['p']-seq[0]['p'],y=(c['p']-b['p'])/(c['t']-b['t']),
                t=b['t'],h=c['t']-b['t'],state=state,source=source,origin=b['t'],target=c['t']))
    return rows

def prefix_caps(groups):
    vel=[]
    for seq in series(groups).values():
        for a,b in zip(seq,seq[1:]):
            vel.append((b['p']-a['p'])/(b['t']-a['t']))
    if not vel:
        raise RuntimeError('No legal within-study temporal differences')
    vel=np.stack(vel)
    return np.maximum(np.percentile(np.abs(vel),90,axis=0),.005)

def source_weights(rows):
    # Each study contributes equal total fitting mass; no specimen pseudoreplication.
    counts=collections.Counter(r['source'] for r in rows)
    w=np.array([1/counts[r['source']] for r in rows],float)
    return w/np.mean(w)

def features(rows,model,variant):
    v=np.stack([r['v'] for r in rows])/model['scale']
    c=np.stack([r['context'] for r in rows])/model['context_scale']
    one=np.eye(9)[[r['state'] for r in rows]]
    age=np.array([(r['t']-7.5)/2 for r in rows])[:,None]
    horizon=np.array([r['h']/(1+r['h']) for r in rows])[:,None]
    if variant=='pooled_ridge':
        # Pooled coordinatewise attenuation, plus strongly shrunk state deviations.
        u=np.tanh(v)
        global_x=np.c_[np.ones(len(rows)),v,u,age,horizon]
        # State-specific speed attenuation coefficients; fixed nine-state pooling.
        local=(one[:,:,None]*u[:,None,:]).reshape(len(rows),-1)
    else:
        # Nonlinear rank4 context x velocity coupling; learned on legal prefixes.
        zv=v@model['basis']; zc=c@model['basis']
        nonlinear=np.tanh(zv)*np.tanh(zc)
        global_x=np.c_[np.ones(len(rows)),zv,zc,np.tanh(zv),nonlinear,age,horizon]
        local=(one[:,:,None]*np.tanh(zv)[:,None,:]).reshape(len(rows),-1)
    x=np.c_[global_x,one,local]
    penalties=np.r_[np.full(global_x.shape[1],10.),np.full(one.shape[1]+local.shape[1],80.)]
    penalties[0]=1.
    return x,penalties

def fit_model(groups,variant,shuffled=False):
    rows=transitions(groups,shuffled)
    if len(rows)<4:
        raise RuntimeError('Fewer than four valid multi-prefix training transitions')
    v=np.stack([r['v'] for r in rows]); c=np.stack([r['context'] for r in rows])
    scale=np.maximum(np.sqrt(np.mean(v*v,axis=0)),.03)
    cscale=np.maximum(np.sqrt(np.mean(c*c,axis=0)),.03)
    # The same 35-program coordinates are used throughout, no re-based subtraction.
    _,_,vt=np.linalg.svd(np.r_[v/scale,c/cscale],full_matrices=False)
    basis=vt[:4].T
    model=dict(scale=scale,context_scale=cscale,basis=basis,cap=prefix_caps(groups),variant=variant)
    x,pen=features(rows,model,variant);w=source_weights(rows)
    # Fit velocity residual around a linear continuation: attenuation is learned.
    y=np.stack([r['y']-r['v'] for r in rows])/scale
    coef=np.linalg.solve(x.T@(w[:,None]*x)+np.diag(pen),x.T@(w[:,None]*y))
    if variant=='context_rank4':
        u,s,vt=np.linalg.svd(coef,full_matrices=False)
        coef=(u[:,:4]*s[:4])@vt[:4]
    model.update(coef=coef,training_transitions=len(rows),training_sources=sorted({r['source'] for r in rows}),
        training_max_target=max(r['target'] for r in rows),parameters=int(coef.size),
        effective_rank=int(np.linalg.matrix_rank(coef)),shuffled=shuffled)
    return model

def predict_velocity(model,requests):
    x,_=features(requests,model,model['variant'])
    v=np.stack([r['v'] for r in requests])+(x@model['coef'])*model['scale']
    return np.clip(v,-model['cap'],model['cap'])

def fit_readout(groups):
    # Gene changes and program changes always come from the identical study/state pair.
    pairs=[]
    for (source,state),seq in series(groups).items():
        for a,b in zip(seq,seq[1:]):
            pairs.append((source,b['p']-a['p'],b['g']-a['g'],a['mask']&b['mask']))
    mask=np.logical_and.reduce([p[3] for p in pairs])
    counts=collections.Counter(p[0] for p in pairs)
    w=np.array([1/counts[p[0]] for p in pairs]);w/=w.mean()
    x=np.stack([p[1] for p in pairs]); y=np.stack([p[2] for p in pairs])
    y[:,~mask]=0
    scale=np.maximum(np.sqrt(np.mean(x*x,axis=0)),.02); z=x/scale
    coef=np.linalg.solve(z.T@(w[:,None]*z)+10*np.eye(z.shape[1]),z.T@(w[:,None]*y))/scale[:,None]
    coef[:,~mask]=0
    return coef,mask,len(pairs)

def request(seq,t,h):
    a,b=seq[-2:]
    return dict(v=(b['p']-a['p'])/(b['t']-a['t']),context=b['p']-seq[0]['p'],
        t=t,h=h,state=b['state'],source=b['source'])

def model_bundle(groups):
    models={name:fit_model(groups,name) for name in MODELS}
    models['time_shuffled']=fit_model(groups,'context_rank4',True)
    coef,mask,pairs=fit_readout(groups)
    return models,coef,mask,pairs

def all_predictions(models,requests):
    v=np.stack([r['v'] for r in requests])
    return {**{name:predict_velocity(models[name],requests) for name in MODELS},
        'time_shuffled':predict_velocity(models['time_shuffled'],requests),'ZERO':np.zeros_like(v),'linear':v,'half':.5*v}

def origin_weights(records,origin):
    official=[r for r in records if r['meta']['source']=='OFFICIAL_PAST' and float(r['meta']['stage'])==origin]
    if not official:
        raise RuntimeError('No legal official origin counts for mixture weighting')
    w=np.sum([r['arrays']['counts'] for r in official],axis=0).astype(float)
    return w/w.sum()

def forecast_packets(groups,models,coef,mask,records,origin,horizon,names,genes):
    requests=[]
    for (source,state),seq in sorted(series(groups).items()):
        # Official origin with no prior is not used for a false cross-study difference.
        if len(seq)>=2:
            requests.append(request(seq,origin,horizon))
    pred=all_predictions(models,requests);weights=origin_weights(records,origin)
    results={}
    for name,vel in pred.items():
        state_delta=np.zeros((len(names),len(genes)),float); state_supported=np.zeros(len(names),bool)
        for s in range(len(names)):
            ii=[i for i,r in enumerate(requests) if r['state']==s]
            if ii:
                # Each eligible source has equal weight within a state.
                state_delta[s]=np.mean(vel[ii],axis=0)*horizon@coef
                state_supported[s]=True
        state_delta[:,~mask]=0
        # Unsupported state mass contributes zero; it is never redistributed.
        delta=weights@state_delta
        results[name]=dict(delta_gene=delta.astype('f4'),feature_mask=mask.copy(),genes=genes.copy(),
            state_delta_gene=state_delta.astype('f4'),state_names=names.copy(),state_weights=weights,
            state_supported=state_supported,origin=np.array(origin),horizon=np.array(horizon))
    return results

def write_index(run,entries,status):
    index=dict(schema='v7.temporal.packet_index.v1',status=status,run=str(run),
        fields=dict(delta_gene='float32[32285] additive mean log1p(CP10K) correction',
            feature_mask='bool[32285] measured mask; false entries exactly zero',genes='official panel order',
            state_delta_gene='float32[9,32285]',state_names='marker lineage labels; not official fine labels',
            state_weights='origin marker-lineage count mixture; no unsupported-mass reallocation'),
        packets=entries,promotion_status='UNPROMOTED_DEVELOPMENT_CANDIDATES',
        integration='Main consumes delta_gene with feature_mask. Verify seal and packet hash before any target scoring.')
    save_json(OUT/'packet_index.json',index,replace=True)

def seal_packets(run,entries,groups,records,provenance,genes,names,bundle,origin):
    models,coef,mask,pairs=bundle
    checkpoint={}
    for name,model in models.items():
        for key in ('scale','context_scale','basis','cap','coef'):
            checkpoint[f'{name}__{key}']=model[key]
    checkpoint.update(gene_readout=coef,feature_mask=mask,genes=genes,state_names=names)
    checkpoint_path=run/f'models/origin_{origin:g}.npz'
    save_npz(checkpoint_path,checkpoint)
    windows=[('H1',1.),('H3',2.)] if origin==8.5 else [('H2',1.)]
    for window,horizon in windows:
        with numeric_lock(f'forecast_{window}'):
            payloads=forecast_packets(groups,models,coef,mask,records,origin,horizon,names,genes)
            diagnostics={n:dict(delta_l2=float(np.linalg.norm(p['delta_gene'])),masked_genes=int(mask.sum()),
                supported_states=int(p['state_supported'].sum()),nonzero_genes=int(np.count_nonzero(p['delta_gene']))) for n,p in payloads.items()}
        for name,payload in payloads.items():
            path=run/f'packets/{window}/{name}.npz';save_npz(path,payload)
            seal_path=path.with_suffix('.seal.json')
            seal=dict(schema='v7.temporal.gene_delta.v1',window=window,variant=name,origin=origin,horizon=horizon,
                packet_path=str(path),packet_sha256=sha(path),checkpoint_sha256=sha(checkpoint_path),
                prediction_sealed_before_target_scoring=True,no_target_input_hashes=provenance['inputs'],
                input_provenance=provenance,diagnostics=diagnostics[name],
                fit=dict(capacity='predeclared alpha10/state80; context output rank4; no hyperparameter search',
                    gene_readout_pairs=pairs,source_centering='within-study/state temporal differences only',
                    programs=35,states=9),
                evidence_limitations='Development and reused studies; unresolved embryo/capture independence; not official score or biological confirmation.')
            save_json(seal_path,seal)
            entries.append(dict(window=window,variant=name,filepath=str(path),seal_path=str(seal_path),
                packet_sha256=seal['packet_sha256'],field='delta_gene',mask_field='feature_mask',genes_field='genes',
                state_field='state_delta_gene',origin=origin,horizon=horizon,status='SEALED'))
        write_index(run,entries,'PARTIALLY_SEALED' if len(entries)<18 else 'ALL_18_PACKETS_SEALED_VALIDATION_PENDING')
        print(json.dumps({'event':'PACKETS_SEALED','window':window,'variants':list(VARIANTS),'index':str(OUT/'packet_index.json')}),flush=True)

def fold_plan(groups,cutoff):
    plans=[];seen=set()
    source_times=collections.defaultdict(set)
    for source,s,t in groups:source_times[source].add(t)
    for source,ts in sorted(source_times.items()):
        ts=sorted(ts)
        for origin,target in zip(ts,ts[1:]):
            if target>cutoff or target<7.5:continue
            key=(origin,target,source)
            if key in seen:continue
            seen.add(key)
            plans.append(dict(scheme='ROLLING_ORIGIN',origin=origin,target=target,valid_source=source,heldout=None))
        # One strict study-held-out final step per source, if identifiable.
        if len(ts)>=3:
            plans.append(dict(scheme='STUDY_HELDOUT_ROLLING',origin=ts[-2],target=ts[-1],valid_source=source,heldout=source))
    return plans

def evaluate_fold(groups,plan,cutoff):
    origin,target=plan['origin'],plan['target']; source=plan['valid_source']
    prefix={k:v for k,v in groups.items() if k[2]<=origin}
    train={k:v for k,v in prefix.items() if k[0]!=plan['heldout']}
    if len(transitions(train))<4:
        return [],dict(plan,reason='fewer than four legal training transitions')
    contexts=series(prefix);req=[];valid=[]
    for (src,s),seq in contexts.items():
        if src!=source or len(seq)<2 or seq[-1]['t']!=origin:continue
        tgt=groups.get((src,s,target))
        if tgt is None:continue
        req.append(request(seq,origin,target-origin));valid.append((seq[-1],tgt))
    if not req:return [],dict(plan,reason='no same-study state with two prefix stages plus held-out future')
    models,coef,mask,pairs=model_bundle(train); preds=all_predictions(models,req)
    assert max(k[2] for k in train)<=origin<target<=cutoff
    train_ids={i for v in train.values() for i in v['ids']}
    valid_ids={i for a,b in valid for i in b['ids']}
    assert not train_ids&valid_ids
    rows=[]
    for i,(base,tgt) in enumerate(valid):
        for specimen in tgt['samples']:
            true_p=specimen['p']-base['p'];true_g=specimen['g']-base['g'];supported=mask&base['mask']&specimen['mask']
            if not supported.any():continue
            zg=float(np.mean(true_g[supported]**2));zp=float(np.mean(true_p**2))
            for name,vel in preds.items():
                dp=vel[i]*(target-origin);dg=dp@coef
                e=float(np.mean((dg[supported]-true_g[supported])**2))
                active=supported&(np.abs(true_g)>.01)
                rows.append(dict(cutoff=cutoff,scheme=plan['scheme'],heldout_study=plan['heldout'] or '',
                    validation_source=source,specimen=specimen['id'],state=req[i]['state'],origin=origin,target=target,
                    horizon=target-origin,variant=name,gene_mse=e,zero_gene_mse=zg,gene_mse_ratio=e/max(zg,1e-12),
                    program_mse=float(np.mean((dp-true_p)**2)),zero_program_mse=zp,
                    gene_direction_agreement=float(np.mean(np.sign(dg[active])==np.sign(true_g[active]))) if active.any() else None,
                    measured_genes=int(supported.sum()),training_groups=len(train),training_transitions=models['pooled_ridge']['training_transitions'],
                    training_max_stage=max(k[2] for k in train),all_future_stages_excluded=True,
                    readout_fit_prefix_only=True,study_heldout_from_fit=bool(plan['heldout']),
                    no_longitudinal_pairing=True,development_reuse=True,biological_independence='UNRESOLVED'))
    return rows,None

def save_csv(path,rows):
    path=guard_output(path)
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['status']);w.writeheader();w.writerows(rows)

def summarize(rows):
    out=[]
    keys=sorted({(r['cutoff'],r['scheme'],r['variant']) for r in rows})
    for cutoff,scheme,name in keys:
        selected=[r for r in rows if (r['cutoff'],r['scheme'],r['variant'])==(cutoff,scheme,name)]
        # Equal study-fold/state/specimen cells are descriptive; also report source-balanced fold ratio.
        folds=collections.defaultdict(list)
        for r in selected:folds[(r['validation_source'],r['origin'],r['target'])].append(r)
        ratios=[np.mean([x['gene_mse'] for x in rr])/max(np.mean([x['zero_gene_mse'] for x in rr]),1e-12) for rr in folds.values()]
        out.append(dict(cutoff=cutoff,scheme=scheme,variant=name,contrasts=len(selected),folds=len(folds),
            sources=len({r['validation_source'] for r in selected}),
            mean_gene_mse=float(np.mean([r['gene_mse'] for r in selected])),
            mean_zero_gene_mse=float(np.mean([r['zero_gene_mse'] for r in selected])),
            mean_fold_gene_mse_ratio=float(np.mean(ratios)),
            mean_program_mse=float(np.mean([r['program_mse'] for r in selected])),
            status='DEVELOPMENT_DIAGNOSTIC_ONLY'))
    return out

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=pathlib.Path,default=OUT/'run_v1')
    parser.add_argument('--skip-validation',action='store_true')
    args=parser.parse_args()
    resource.setrlimit(resource.RLIMIT_AS,(24*GIB,24*GIB))
    global np
    import numpy as _np
    np=_np
    run=guard_output(args.out/'RUN.json').parent
    save_json(run/'RUN.json',dict(status='RUNNING',code_sha256=sha(__file__),blas_threads=1,
        address_space_limit_gib=24,disk_reserve_gib=10,numeric_lock=str(LOCK),
        variants=list(VARIANTS),no_hyperparameter_search=True,official_calls=0))
    entries=[];prepared=[]
    # Seal H1/H3 before opening any stage9.5 moment.
    for cutoff in (8.5,9.5):
        records,provenance=load_inputs(cutoff)
        save_json(run/f'inputs/origin_{cutoff:g}.json',provenance)
        with numeric_lock(f'fit_origin_{cutoff:g}'):
            groups,genes,names=make_groups(records)
            bundle=model_bundle(groups)
            print(json.dumps({'event':'NEW_MODELS_FIT','cutoff':cutoff,'groups':len(groups),
                'transitions':bundle[0]['pooled_ridge']['training_transitions'],
                'models':{n:{k:m[k] for k in ('parameters','effective_rank','training_max_target','training_sources')} for n,m in bundle[0].items()},
                'gene_mask_count':int(bundle[2].sum())}),flush=True)
        seal_packets(run,entries,groups,records,provenance,genes,names,bundle,cutoff)
        prepared.append((cutoff,groups))
    all_rows=[];skipped=[]
    if not args.skip_validation:
        for cutoff,groups in prepared:
            for j,plan in enumerate(fold_plan(groups,cutoff)):
                with numeric_lock(f'validation_{cutoff:g}_{j}'):
                    rows,skip=evaluate_fold(groups,plan,cutoff)
                if skip:skipped.append(dict(cutoff=cutoff,**skip))
                all_rows.extend(rows)
                print(json.dumps({'event':'FORWARD_FOLD','cutoff':cutoff,**plan,'error_rows':len(rows),'skipped':skip is not None}),flush=True)
        save_csv(run/'forecast_errors.csv',all_rows)
        with numeric_lock('summarize_validation'):
            summary=summarize(all_rows)
        save_csv(run/'forecast_error_summary.csv',summary)
        save_json(run/'skipped_folds.json',skipped)
    status='SEALED_WITH_FORWARD_DIAGNOSTICS' if all_rows else 'SEALED_NO_VALIDATION'
    write_index(run,entries,status)
    save_json(run/'COMPLETE.json',dict(status=status,packets=len(entries),forecast_error_rows=len(all_rows),
        errors_csv_sha256=sha(run/'forecast_errors.csv') if all_rows else None,
        code_sha256=sha(__file__),official_calls=0,target_arrays_read=False,
        independent_development_validation=False,biological_validation=False,
        warning='No target-score improvement claim. Study-heldout folds are development diagnostics on reused sources, not independent biological validation.'))
    print(json.dumps({'event':'COMPLETE','status':status,'packets':len(entries),'error_rows':len(all_rows),'out':str(run)}),flush=True)

if __name__=='__main__':
    main()
