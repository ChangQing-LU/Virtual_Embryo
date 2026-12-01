"""A2: one source-calibrated empirical-Bayes uncertainty gate, no scorer."""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import argparse,collections,csv,json,pathlib,resource,time
from temporal import fit as v1
from temporal import audit_v2 as audit
np=None
VARIANT='source_uncertainty_EB'
RUN=v1.OUT/'run_v2'
CACHE={}
CAL_CACHE={}

def group_key(groups):return tuple(sorted(groups))

def base_fit(groups,kind='pooled_ridge'):
    key=group_key(groups)
    if key not in CACHE:
        coef,mask,_=v1.fit_readout(groups)
        CACHE[key]=dict(coef=coef,mask=mask,models={})
    item=CACHE[key]
    if kind not in item['models']:item['models'][kind]=v1.fit_model(groups,kind)
    return item['models'][kind],item['coef'],item['mask']

def source_calibration(groups):
    """At most two most-recent genuine forward contrasts per excluded study."""
    key=group_key(groups)
    if key in CAL_CACHE:return CAL_CACHE[key]
    times=collections.defaultdict(set)
    for source,state,t in groups:times[source].add(t)
    rows=[];skips=[]
    for source,values in sorted(times.items()):
        ts=sorted(values)
        for origin,target in list(zip(ts,ts[1:]))[-2:]:
            plan=dict(origin=origin,target=target,valid_source=source,heldout=source,scheme='INNER_STUDY_HELDOUT_FORWARD')
            data=audit.validation_context(groups,plan)
            if data is None:
                skips.append(dict(source=source,origin=origin,target=target,reason='insufficient strict other-study prefix'))
                continue
            train,req,valid=data
            assert source not in {k[0] for k in train}
            model,coef,mask=base_fit(train);p=v1.predict_velocity(model,req)
            distance=audit.context_distance(train,req,model)
            for i,(base,tgt) in enumerate(valid):
                pred=p[i]*req[i]['h']@coef
                for sample in tgt['samples']:
                    m=mask&base['mask']&sample['mask']
                    if not m.any():continue
                    y=sample['g']-base['g']
                    rows.append(dict(source=source,state=req[i]['state'],origin=origin,target=target,horizon=target-origin,
                        specimen=sample['id'],alignment=float(np.mean(pred[m]*y[m])),
                        energy=float(np.mean(pred[m]**2)),zero=float(np.mean(y[m]**2)),
                        context_distance=float(distance[i]),training_latest=max(k[2] for k in train),
                        validation_study_excluded=True,training_sources=','.join(sorted({k[0] for k in train}))))
    CAL_CACHE[key]=(rows,skips)
    return rows,skips

def aggregate_source(rows):
    out=[]
    for source in sorted({r['source'] for r in rows}):
        rr=[r for r in rows if r['source']==source]
        # Equal state mass within a study; captures/specimens never count as studies.
        states=sorted({r['state'] for r in rr})
        out.append(dict(source=source,alignment=float(np.mean([np.mean([r['alignment'] for r in rr if r['state']==s]) for s in states])),
            energy=float(np.mean([np.mean([r['energy'] for r in rr if r['state']==s]) for s in states]))))
    return out

def fit_gate(groups):
    rows,skips=source_calibration(groups);sources=aggregate_source(rows);K=len(sources)
    gates=np.zeros(9);dist=np.zeros(9);hmax=np.zeros(9);support=np.zeros(9,dtype='i4')
    detail=[];global_mu=0.;global_se=0.;global_gate=0.;global_b=0.
    if K>=2:
        a=np.array([r['alignment'] for r in sources]);b=np.array([r['energy'] for r in sources])
        global_b=float(b.mean());global_mu=float(a.mean()/max(global_b,1e-12))
        global_se=float(np.std(a-global_mu*b,ddof=1)/np.sqrt(K)/max(global_b,1e-12))
        global_gate=float(np.clip(global_mu*K/(K+1)-global_se,0,1))
    for state in range(9):
        rr=[r for r in rows if r['state']==state];ss=aggregate_source(rr);k=len(ss);support[state]=k
        if K<2 or k<2:
            detail.append(dict(state=state,sources=k,gate=0.,reason='fewer_than_two_calibration_studies'))
            continue
        a=np.array([r['alignment'] for r in ss]);b=np.array([r['energy'] for r in ss])
        prior=2*global_b
        mu=float((a.sum()+prior*global_gate)/max(b.sum()+prior,1e-12))
        se=float(np.std(a-mu*b,ddof=1)/np.sqrt(k)/max(b.mean()+prior/k,1e-12))
        gates[state]=np.clip(mu-se,0,1)
        dist[state]=np.percentile([r['context_distance'] for r in rr],90)
        hmax[state]=max(r['horizon'] for r in rr)
        detail.append(dict(state=state,sources=k,gate=float(gates[state]),pooled_mu=mu,source_cluster_se=se,
            context90=float(dist[state]),horizon_max=float(hmax[state]),reason='source_cluster_lower_bound'))
    report=dict(calibration_sources=K,calibration_source_names=[r['source'] for r in sources],
        calibration_rows=len(rows),calibration_latest=max((r['target'] for r in rows),default=None),
        global_mu=global_mu,global_source_se=global_se,global_gate=global_gate,
        global_energy_scale=global_b,state_details=detail,skipped_inner_folds=skips,
        frozen_hyperparameters=dict(global_prior_equivalent_sources=1,state_prior_equivalent_sources=2,
            uncertainty_standard_errors=1,minimum_calibration_sources=2,context_quantile=.9),
        no_outer_validation_targets=True,no_hyperparameter_sweep=True)
    return dict(gates=gates,context90=dist,horizon_max=hmax,source_support=support,report=report,rows=rows)

def gated_predictions(groups,model,gate,requests):
    raw=v1.predict_velocity(model,requests);distance=audit.context_distance(groups,requests,model)
    multipliers=np.zeros(len(requests))
    for i,r in enumerate(requests):
        s=r['state'];h=r['h'];hm=gate['horizon_max'][s]
        if gate['source_support'][s]<2 or hm<=0 or h>2*hm:continue
        context_factor=min(1,float(gate['context90'][s])/max(float(distance[i]),1e-12))**2
        multipliers[i]=gate['gates'][s]*context_factor*min(1,hm/h)
    return raw*multipliers[:,None],multipliers

def final_payload(groups,records,genes,names,model,coef,mask,gate,origin,horizon):
    req=[v1.request(seq,origin,horizon) for key,seq in sorted(v1.series(groups).items()) if len(seq)>=2]
    p,factors=gated_predictions(groups,model,gate,req)
    state=np.zeros((9,32285));supported=np.zeros(9,bool);state_factor=np.zeros(9)
    for s in range(9):
        ix=[i for i,r in enumerate(req) if r['state']==s]
        if ix:
            state[s]=np.mean(p[ix],axis=0)*horizon@coef
            state_factor[s]=np.mean(factors[ix]);supported[s]=state_factor[s]>0
    state[:,~mask]=0;weights=v1.origin_weights(records,origin);delta=weights@state
    assert np.isfinite(delta).all() and (delta[~mask]==0).all()
    return dict(delta_gene=delta.astype('f4'),feature_mask=mask.copy(),genes=genes.copy(),
        state_delta_gene=state.astype('f4'),state_names=names.copy(),state_weights=weights,
        state_supported=supported,state_gate=gate['gates'].copy(),effective_state_gate=state_factor,
        source_calibration_support=gate['source_support'].copy(),origin=np.array(origin),horizon=np.array(horizon))

def outer_evaluate(groups,plan,cutoff):
    data=audit.validation_context(groups,plan)
    if data is None:return [],[],None
    train,req,valid=data
    model,coef,mask=base_fit(train);gate=fit_gate(train)
    assert gate['report']['calibration_latest'] is None or gate['report']['calibration_latest']<=plan['origin']
    if plan['heldout']:
        assert plan['heldout'] not in gate['report']['calibration_source_names']
    raw=v1.predict_velocity(model,req);gated,factors=gated_predictions(train,model,gate,req)
    context_model,_,_=base_fit(train,'context_rank4');context=v1.predict_velocity(context_model,req)
    preds={'ZERO':np.zeros_like(raw),'v1_pooled_ridge':raw,'v1_context_rank4':context,VARIANT:gated}
    distance=audit.context_distance(train,req,model);rows=[];attrs=[]
    for i,(base,tgt) in enumerate(valid):
        for sample in tgt['samples']:
            m=mask&base['mask']&sample['mask']
            if not m.any():continue
            yg=sample['g']-base['g'];yp=sample['p']-base['p'];zero=float(np.mean(yg[m]**2))
            for name,velocity in preds.items():
                dp=velocity[i]*req[i]['h'];dg=dp@coef
                rows.append(dict(cutoff=cutoff,scheme=plan['scheme'],validation_source=plan['valid_source'],
                    heldout_study=plan['heldout'] or '',state=req[i]['state'],specimen=sample['id'],
                    origin=plan['origin'],target=plan['target'],variant=name,
                    gene_mse=float(np.mean((dg[m]-yg[m])**2)),zero_gene_mse=zero,
                    program_mse=float(np.mean((dp-yp)**2)),zero_program_mse=float(np.mean(yp**2)),
                    measured_genes=int(m.sum()),effective_gate=float(factors[i]) if name==VARIANT else None,
                    gate_training_sources=gate['report']['calibration_sources'],
                    gate_training_latest=gate['report']['calibration_latest'],
                    training_max_stage=max(k[2] for k in train),
                    outer_target_excluded_from_all_fits=True,outer_heldout_study_excluded=bool(plan['heldout']),
                    development_reuse=True,biological_independence='UNRESOLVED'))
            pred=raw[i]*req[i]['h']@coef;oracle=yp@coef
            dynamic=pred[m]-oracle[m];readout=oracle[m]-yg[m];recent=req[i]['v']*req[i]['h']
            attrs.append(dict(cutoff=cutoff,scheme=plan['scheme'],source=plan['valid_source'],state=req[i]['state'],
                specimen=sample['id'],origin=plan['origin'],target=plan['target'],horizon=req[i]['h'],
                context_distance=float(distance[i]),
                recent_velocity_future_cosine=float(recent@yp/(np.linalg.norm(recent)*np.linalg.norm(yp)+1e-12)),
                recent_velocity_norm_ratio=float(np.linalg.norm(recent)/(np.linalg.norm(yp)+1e-12)),
                pooled_program_mse_ratio=float(np.mean((raw[i]*req[i]['h']-yp)**2)/max(np.mean(yp**2),1e-12)),
                pooled_gene_mse=float(np.mean((pred[m]-yg[m])**2)),zero_gene_mse=zero,
                oracle_readout_mse=float(np.mean(readout**2)),dynamics_mapped_mse=float(np.mean(dynamic**2)),
                dynamics_readout_cross=float(2*np.mean(dynamic*readout)),
                oracle_readout_mse_ratio=float(np.mean(readout**2)/max(zero,1e-12)),
                predicted_gene_energy=float(np.mean(pred[m]**2)),predicted_gene_alignment=float(np.mean(pred[m]*yg[m])),
                measured_genes=int(m.sum()),training_latest=max(k[2] for k in train)))
    return rows,attrs,gate['report']

def summarize(rows):
    result=[]
    for cutoff,scheme,name in sorted({(r['cutoff'],r['scheme'],r['variant']) for r in rows}):
        rr=[r for r in rows if (r['cutoff'],r['scheme'],r['variant'])==(cutoff,scheme,name)]
        folds=collections.defaultdict(list)
        for r in rr:folds[(r['validation_source'],r['origin'],r['target'])].append(r)
        ratios=[np.mean([x['gene_mse'] for x in ss])/max(np.mean([x['zero_gene_mse'] for x in ss]),1e-12) for ss in folds.values()]
        result.append(dict(cutoff=cutoff,scheme=scheme,variant=name,contrasts=len(rr),folds=len(folds),
            mean_gene_mse=float(np.mean([r['gene_mse'] for r in rr])),
            mean_fold_gene_mse_ratio=float(np.mean(ratios)),
            nonzero_gate_fraction=float(np.mean([r['effective_gate']>0 for r in rr])) if name==VARIANT else None))
    return result

def index_publish(entries,status):
    index=dict(schema='v7.temporal.packet_index.v1',iteration='A2',status=status,run=str(RUN),packets=entries,
        fields=dict(delta_gene='float32[32285] additive gene-space correction',feature_mask='bool[32285]',genes='official panel order'),
        v1_comparison_index=str(v1.OUT/'packet_index.json'),variant=VARIANT,promotion_status='DEVELOPMENT_ONLY')
    v1.save_json(RUN/'packet_index.json',index,replace=True)
    v1.save_json(v1.OUT/'packet_index_v2.json',index,replace=True)

def main():
    global np
    resource.setrlimit(resource.RLIMIT_AS,(24*v1.GIB,24*v1.GIB))
    import numpy as _np
    np=_np;v1.np=np;audit.np=np
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=pathlib.Path,default=RUN);args=parser.parse_args()
    if args.out.resolve()!=RUN.resolve():raise ValueError('A2 fixed fresh run_v2 only; preserve immutable runs')
    policy=RUN/'POLICY.json'
    v1.save_json(RUN/'RUN.json',dict(status='RUNNING',variant=VARIANT,code_sha256=v1.sha(__file__),
        policy_sha256=v1.sha(policy),reuse_v1_full_origin_checkpoints=True,blas_threads=1,address_space_gib=24,
        disk_reserve_gib=10,numeric_lock=str(v1.LOCK),architecture_count=1,no_target_scorer=True))
    entries=[];all_errors=[];all_attributions=[];all_outer_gates=[]
    for cutoff in (8.5,9.5):
        records,provenance=v1.load_inputs(cutoff)
        provenance.update(a2_code_sha256=v1.sha(__file__),a2_policy_sha256=v1.sha(policy))
        v1.save_json(RUN/f'inputs/origin_{cutoff:g}.json',provenance)
        checkpoint=v1.OUT/f'run_v1/models/origin_{cutoff:g}.npz'
        with np.load(checkpoint,allow_pickle=False) as z:prior={k:z[k] for k in z.files}
        checkpoint_sha=v1.sha(checkpoint)
        with v1.numeric_lock(f'A2_BATCH_origin_{cutoff:g}'):
            start=time.monotonic();groups,genes,names=v1.make_groups(records)
            full_model={k:prior[f'pooled_ridge__{k}'] for k in ('scale','context_scale','basis','cap','coef')}
            full_model['variant']='pooled_ridge';coef=prior['gene_readout'];mask=prior['feature_mask']
            assert np.array_equal(genes,prior['genes'])
            CACHE[group_key(groups)]=dict(coef=coef,mask=mask,models={'pooled_ridge':full_model})
            # Nested training-side studies calibrate this one gate; no target scoring.
            gate=fit_gate(groups)
            payloads={w:final_payload(groups,records,genes,names,full_model,coef,mask,gate,cutoff,h)
                for w,h in ([('H1',1.),('H3',2.)] if cutoff==8.5 else [('H2',1.)])}
            print(json.dumps(dict(event='A2_EB_GATE_FIT',cutoff=cutoff,calibration_sources=gate['report']['calibration_sources'],
                calibration_rows=gate['report']['calibration_rows'],state_gates=gate['gates'].tolist(),
                supported_states=int(np.count_nonzero(gate['source_support']>=2)))),flush=True)
            errors=[];attrs=[];outer_gates=[]
            for j,plan in enumerate(v1.fold_plan(groups,cutoff)):
                rr,aa,gg=outer_evaluate(groups,plan,cutoff);errors.extend(rr);attrs.extend(aa)
                if gg:outer_gates.append(dict(plan=plan,gate=gg))
                if time.monotonic()-start>90:raise RuntimeError('Bounded 90-second compute batch exceeded')
            summary=summarize(errors);attr_summary=audit.summarize_attribution(attrs)
            context_relation={}
            if attrs:
                dd=np.array([r['context_distance'] for r in attrs]);ee=np.array([r['pooled_gene_mse']/max(r['zero_gene_mse'],1e-12) for r in attrs]);threshold=float(np.median(dd))
                context_relation=dict(median_context_distance=threshold,
                    mse_ratio_low_distance=float(np.mean(ee[dd<=threshold])),
                    mse_ratio_high_distance=float(np.mean(ee[dd>threshold])) if (dd>threshold).any() else None)
            numerical_status={w:dict(nonzero_genes=int(np.count_nonzero(p['delta_gene'])),
                l2=float(np.linalg.norm(p['delta_gene'])),effective_state_gates=p['effective_state_gate'].tolist(),
                masked_genes=int(p['feature_mask'].sum())) for w,p in payloads.items()}
            print(json.dumps(dict(event='A2_BATCH_COMPUTE_COMPLETE',cutoff=cutoff,seconds=time.monotonic()-start,
                errors=len(errors),packet_status=numerical_status)),flush=True)
        # All disk writes, compression and hashing are outside numeric.lock.
        gate_path=RUN/f'models/origin_{cutoff:g}_gate.json';v1.save_json(gate_path,gate['report'])
        v1.save_csv(RUN/f'calibration_origin_{cutoff:g}.csv',gate['rows'])
        v1.save_json(RUN/f'context_attribution_origin_{cutoff:g}.json',context_relation)
        model_path=RUN/f'models/origin_{cutoff:g}.npz'
        model_payload={**prior,**{f'EB__{k}':gate[k] for k in ('gates','context90','horizon_max','source_support')}}
        v1.save_npz(model_path,model_payload)
        for window,payload in payloads.items():
            packet_path=RUN/f'packets/{window}/{VARIANT}.npz';v1.save_npz(packet_path,payload)
            seal_path=packet_path.with_suffix('.seal.json');digest=v1.sha(packet_path)
            seal=dict(schema='v7.temporal.gene_delta.v1',iteration='A2',variant=VARIANT,window=window,
                origin=cutoff,horizon=2. if window=='H3' else 1.,packet_path=str(packet_path),packet_sha256=digest,
                checkpoint_sha256=v1.sha(model_path),reused_v1_checkpoint=str(checkpoint),reused_v1_checkpoint_sha256=checkpoint_sha,
                gate_path=str(gate_path),gate_sha256=v1.sha(gate_path),policy_sha256=v1.sha(policy),
                prediction_sealed_before_target_scoring=True,no_target_input_hashes=provenance['inputs'],input_provenance=provenance,
                numerical_status=numerical_status[window],
                gate_fit='other-study-only forward calibration; nested within each outer training prefix; no parameter sweep',
                target_scorer_read=False,official_calls=0,development_independent=False,biological_independence='UNRESOLVED')
            v1.save_json(seal_path,seal)
            entries.append(dict(window=window,variant=VARIANT,filepath=str(packet_path),seal_path=str(seal_path),
                packet_sha256=digest,field='delta_gene',mask_field='feature_mask',genes_field='genes',
                state_field='state_delta_gene',status='SEALED',origin=cutoff,horizon=seal['horizon']))
        all_errors.extend(errors);all_attributions.extend(attrs);all_outer_gates.extend(outer_gates)
        v1.save_csv(RUN/f'forecast_errors_origin_{cutoff:g}.csv',errors)
        v1.save_csv(RUN/f'forecast_summary_origin_{cutoff:g}.csv',summary)
        v1.save_csv(RUN/f'failure_attribution_origin_{cutoff:g}.csv',attrs)
        v1.save_csv(RUN/f'failure_attribution_summary_origin_{cutoff:g}.csv',attr_summary)
        index_publish(entries,'ALL_A2_PACKETS_SEALED' if len(entries)==3 else 'H1_H3_SEALED_H2_PENDING')
        print(json.dumps(dict(event='A2_PACKETS_SEALED',windows=list(payloads),index=str(v1.OUT/'packet_index_v2.json'))),flush=True)
    v1.save_csv(RUN/'forecast_errors.csv',all_errors)
    v1.save_csv(RUN/'failure_attribution.csv',all_attributions)
    v1.save_json(RUN/'outer_gate_audit.json',all_outer_gates)
    v1.save_json(RUN/'COMPLETE.json',dict(status='COMPLETE',iteration='A2',packets=3,forecast_error_rows=len(all_errors),
        attribution_rows=len(all_attributions),variant=VARIANT,policy_sha256=v1.sha(policy),
        architecture_count=1,official_calls=0,target_scorer_read=False,
        independent_development_evidence=False,biological_independence='UNRESOLVED',
        note='Nested unsupported source/state/horizon gates shrink exactly to ZERO; no improvement claim without paired source-only evidence.'))
    print(json.dumps(dict(event='A2_COMPLETE',packets=3,error_rows=len(all_errors),out=str(RUN))),flush=True)

if __name__=='__main__':main()
