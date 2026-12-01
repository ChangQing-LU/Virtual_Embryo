"""Postseal H2 error attribution. Target means are diagnostics, never predictors."""
from common import *
import gc
def main():
    folder=ROOT/'experiments/H2';seal=folder/'GENERATION_COMPLETE.json';assert seal.exists()
    b=load(folder/'BASE.npz');U=old.unit('H2');raw=np.asarray(U['raw_labels'],str)
    x,labels,ids,binding=core.official(10.5);labels=np.asarray(labels,str)
    target={s:np.asarray(x[labels==s].mean(0),dtype='f8').ravel() for s in set(labels)}
    rows=[]
    for path in sorted(folder.glob('LCMT_*.npz')):
        a=load(path);p=a['prediction'];newstates=raw[a['rows']];oldstates=raw[b['rows']]
        for state in sorted(set(oldstates)):
            origin_mask=oldstates==state;new=newstates==state
            if state not in target:
                rows.append(dict(candidate=path.stem,state=state,status='TARGET_NATIVE_STATE_NOT_EXACTLY_MATCHED',cells=int(origin_mask.sum()),
                    changed_donors=int(origin_mask.sum())-len(np.intersect1d(b['ids'][origin_mask],a['ids'][new])),
                    target_annotation='POSTSEAL_EVALUATION_ONLY; no mapping fitted to target'))
                continue
            m0=b['prediction'][origin_mask].mean(0,dtype='f8');m1=p[new].mean(0,dtype='f8');truth=target[state]
            d=truth-m0;update=m1-m0;zero=np.mean(d*d);error=np.mean((truth-m1)**2)
            den=np.linalg.norm(d)*np.linalg.norm(update)
            rows.append(dict(candidate=path.stem,state=state,status='EXACT_NATIVE_POSTSEAL_EVALUATION',cells=int(origin_mask.sum()),
                target_cells=int(np.sum(labels==state)),changed_donors=int(origin_mask.sum())-len(np.intersect1d(b['ids'][origin_mask],a['ids'][new])),
                baseline_centroid_MSE=float(zero),new_centroid_MSE=float(error),centroid_MSE_ratio=float(error/zero) if zero>0 else None,
                update_future_direction_cosine=float(np.dot(update,d)/den) if den>0 else None,
                centroid_update_L2=float(np.linalg.norm(update)),baseline_future_delta_L2=float(np.linalg.norm(d)),
                centroid_sign_accuracy=float(np.mean(np.sign(update[np.abs(d)>1e-5])==np.sign(d[np.abs(d)>1e-5]))) if np.any(np.abs(d)>1e-5) else None,
                target_annotation='POSTSEAL_EVALUATION_ONLY',not_for_H4_parameter_selection=True))
        del a,p;gc.collect()
    table(ROOT/'evidence/H2_SELECTION_CENTROID_DIAGNOSIS.csv',rows)
    save(ROOT/'manifests/H2_CENTROID_DIAGNOSTIC_SEAL.json',dict(created=now(),target_source=binding,
        target_used_only_after_generation_SHA=sha(seal),source_inputs_frozen=True,H4_parameter_feedback=False,
        evidence_class='DEV_DIAGNOSTIC_NOT_ORACLE_MODEL',official_calls=0))
    print('H2_SELECTION_DIAGNOSIS_COMPLETE',len(rows),flush=True)
if __name__=='__main__':
    command()
    with lock():main()
