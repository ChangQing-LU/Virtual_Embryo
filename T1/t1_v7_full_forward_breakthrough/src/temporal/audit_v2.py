"""Source-only A2 error attribution; imports only this lane's frozen v1 code."""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
import collections,json,pathlib,resource
from temporal import fit as v1
np=None

def validation_context(groups,plan):
    origin,target=plan['origin'],plan['target'];source=plan['valid_source']
    prefix={k:v for k,v in groups.items() if k[2]<=origin}
    train={k:v for k,v in prefix.items() if k[0]!=plan['heldout']}
    if len(v1.transitions(train))<4:return None
    req=[];valid=[]
    for (src,state),seq in v1.series(prefix).items():
        if src!=source or len(seq)<2 or seq[-1]['t']!=origin:continue
        target_group=groups.get((src,state,target))
        if target_group is None:continue
        req.append(v1.request(seq,origin,target-origin));valid.append((seq[-1],target_group))
    if not req:return None
    assert max(k[2] for k in train)<=origin<target
    assert not ({i for v in train.values() for i in v['ids']}&{i for b,t in valid for i in t['ids']})
    return train,req,valid

def context_distance(train,req,model):
    examples=v1.transitions(train)
    distances=[]
    for r in req:
        peers=[x for x in examples if x['state']==r['state']]
        if not peers:peers=examples
        d=[np.mean(((r['v']-x['v'])/model['scale'])**2)+
            .25*np.mean(((r['context']-x['context'])/model['context_scale'])**2) for x in peers]
        distances.append(float(np.sqrt(min(d))))
    return np.asarray(distances)

def attribute_fold(groups,plan,cutoff):
    data=validation_context(groups,plan)
    if data is None:return []
    train,req,valid=data
    model=v1.fit_model(train,'pooled_ridge');coef,mask,_=v1.fit_readout(train)
    velocity=v1.predict_velocity(model,req);distance=context_distance(train,req,model)
    rows=[]
    for i,(base,target) in enumerate(valid):
        for specimen in target['samples']:
            y=specimen['p']-base['p'];yg=specimen['g']-base['g']
            p=velocity[i]*req[i]['h']; raw=req[i]['v']*req[i]['h']
            m=mask&base['mask']&specimen['mask']
            if not m.any():continue
            oracle=y@coef;pred=p@coef;errdyn=pred[m]-oracle[m];errread=oracle[m]-yg[m]
            zero=float(np.mean(yg[m]**2));ps=float(np.mean(y*y))
            alignment=float(raw@y/(np.linalg.norm(raw)*np.linalg.norm(y)+1e-12))
            rows.append(dict(cutoff=cutoff,scheme=plan['scheme'],source=plan['valid_source'],state=req[i]['state'],
                specimen=specimen['id'],origin=plan['origin'],target=plan['target'],horizon=req[i]['h'],
                context_distance=distance[i],recent_velocity_future_cosine=alignment,
                recent_velocity_norm_ratio=float(np.linalg.norm(raw)/(np.linalg.norm(y)+1e-12)),
                pooled_program_mse_ratio=float(np.mean((p-y)**2)/max(ps,1e-12)),
                pooled_gene_mse=float(np.mean((pred[m]-yg[m])**2)),zero_gene_mse=zero,
                oracle_readout_mse=float(np.mean(errread**2)),
                dynamics_mapped_mse=float(np.mean(errdyn**2)),
                dynamics_readout_cross=float(2*np.mean(errdyn*errread)),
                oracle_readout_mse_ratio=float(np.mean(errread**2)/max(zero,1e-12)),
                predicted_gene_energy=float(np.mean(pred[m]**2)),
                predicted_gene_alignment=float(np.mean(pred[m]*yg[m])),
                measured_genes=int(m.sum()),training_latest=max(k[2] for k in train)))
    return rows

def summarize_attribution(rows):
    result=[]
    for cutoff,scheme,source in sorted({(r['cutoff'],r['scheme'],r['source']) for r in rows}):
        rr=[r for r in rows if (r['cutoff'],r['scheme'],r['source'])==(cutoff,scheme,source)]
        avg=lambda key:float(np.mean([r[key] for r in rr]))
        zero=avg('zero_gene_mse')
        result.append(dict(cutoff=cutoff,scheme=scheme,source=source,contrasts=len(rr),
            recent_velocity_reversal_fraction=float(np.mean([r['recent_velocity_future_cosine']<0 for r in rr])),
            mean_recent_future_cosine=avg('recent_velocity_future_cosine'),
            median_recent_velocity_overshoot=float(np.median([r['recent_velocity_norm_ratio'] for r in rr])),
            pooled_gene_mse_ratio=avg('pooled_gene_mse')/max(zero,1e-12),
            oracle_readout_mse_ratio=avg('oracle_readout_mse')/max(zero,1e-12),
            mapped_dynamics_error_ratio=avg('dynamics_mapped_mse')/max(zero,1e-12),
            cross_error_ratio=avg('dynamics_readout_cross')/max(zero,1e-12),
            mean_context_distance=avg('context_distance'),
            posthoc_scalar_optimum_NOT_EVALUATED=float(np.clip(avg('predicted_gene_alignment')/max(avg('predicted_gene_energy'),1e-12),0,1))))
    return result

def main():
    resource.setrlimit(resource.RLIMIT_AS,(24*v1.GIB,24*v1.GIB))
    global np
    import numpy as _np
    np=_np;v1.np=np
    out=v1.OUT/'run_v2'
    v1.save_json(out/'ATTRIBUTION_STARTED.json',dict(status='RUNNING_SOURCE_ONLY_ATTRIBUTION',
        code_sha256=v1.sha(__file__),v1_code_sha256=v1.sha(v1.__file__),target_scorer_read=False))
    all_rows=[]
    for cutoff in (8.5,9.5):
        records,provenance=v1.load_inputs(cutoff)
        with v1.numeric_lock(f'A2_attribution_groups_{cutoff:g}'):
            groups,_,_=v1.make_groups(records)
        for j,plan in enumerate(v1.fold_plan(groups,cutoff)):
            with v1.numeric_lock(f'A2_attribution_{cutoff:g}_{j}'):
                rr=attribute_fold(groups,plan,cutoff)
            all_rows.extend(rr)
        print(json.dumps(dict(event='A2_ATTRIBUTION_CUTOFF',cutoff=cutoff,rows=len(all_rows))),flush=True)
    with v1.numeric_lock('A2_attribution_summary'):
        summary=summarize_attribution(all_rows)
    v1.save_csv(out/'failure_attribution.csv',all_rows)
    v1.save_csv(out/'failure_attribution_summary.csv',summary)
    print(json.dumps(dict(event='A2_ATTRIBUTION_COMPLETE',rows=len(all_rows),summary=summary)),flush=True)

if __name__=='__main__':main()
