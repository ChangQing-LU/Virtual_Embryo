"""Materialize only real nonidentity source-only H4 selector predictions."""
from common import *
import argparse,gc
def main():
    import anndata as ad
    import pandas as pd
    folder=ROOT/'experiments/H4';assert (folder/'GENERATION_COMPLETE.json').exists()
    freeze=json.loads((folder/'GENERATION_COMPLETE.json').read_text())
    for name,h in freeze['packets'].items():assert sha(folder/name)==h
    repair=folder/'FRONTIER_REPAIR_SEAL.json'
    if repair.exists():
        extra=json.loads(repair.read_text())
        for name,h in extra['packets'].items():assert sha(folder/name)==h
        freeze['packets'].update(extra['packets'])
    base=load(folder/'BASE.npz');p0=base['prediction'];ids0=base['ids'];rows0=base['rows'];assert digest(p0)==MATRIX_SHA
    scorefile=ROOT/'models/H4_MATURITY_SCORES.npz';score=load(scorefile);source_ids=score['ids']
    # Reuse native source identity metadata; no target access.
    U=old.unit('H4');states=np.asarray(U['raw_labels'],str)
    np.testing.assert_array_equal(source_ids,U['ids']);assert digest(source_ids)==freeze['source_ID_SHA']
    baseq=np.bincount(U['labels'][rows0],minlength=len(U['names']))
    np.testing.assert_array_equal(baseq,freeze['fine_quotas'])
    z0=np.asarray(U['scores'][rows0],dtype='f8');cov0=np.cov(z0,rowvar=False)
    pair_rng=np.random.default_rng(1301);pa=pair_rng.integers(3000,size=10000);pbidx=pair_rng.integers(3000,size=10000)
    dist0=np.linalg.norm(z0[pa]-z0[pbidx],axis=1)
    risk=[];lineages=[]
    paths=[folder/n for n in sorted(freeze['packets']) if n.startswith('LCMT_')]
    for path in paths:
        name=path.stem;dest=ROOT/'predictions'/f'H4_ALPHA_D3_{name}_EXPLORATORY.h5ad'
        assert not any(z.exists() for z in (dest,dest.with_suffix('.json'),dest.with_suffix('.SOURCE_LINEAGE.npz'))),'Refuse overwriting H4 output'
        a=load(path);p=a['prediction'];rows=a['rows'];ids=a['ids'];meta=json.loads(path.with_suffix('.json').read_text())
        assert sha(path)==meta['packet_SHA'];assert digest(p)==meta['prediction_SHA'];assert not np.array_equal(rows,rows0)
        np.testing.assert_array_equal(source_ids[rows],ids)
        np.testing.assert_array_equal(U['ids'][rows],ids)
        np.testing.assert_array_equal(np.bincount(U['labels'][rows],minlength=len(U['names'])),baseq)
        iv=core.integrity(p,ids);assert p.dtype==np.float32
        # Each row is D3 of an actual admitted source donor, preserving its own zero support.
        for lo in range(0,3000,128):assert np.array_equal(p[lo:lo+128]==0,U['x'][rows[lo:lo+128]].toarray()==0)
        obs=pd.DataFrame(index=[f'pred_{i:04d}' for i in range(len(p))])
        data=ad.AnnData(sparse.csr_matrix(p),obs=obs,var=pd.DataFrame(index=core.panel()))
        csr_bound=data.X.data.nbytes+data.X.indices.nbytes+data.X.indptr.nbytes
        guard(csr_bound*1.1+(8<<20));data.write_h5ad(dest,compression='gzip');guard()
        read=ad.read_h5ad(dest);back=read.X.toarray()
        np.testing.assert_array_equal(back,p);np.testing.assert_array_equal(read.var_names.to_numpy(str),core.panel())
        npz(dest.with_suffix('.SOURCE_LINEAGE.npz'),rows=rows,ids=ids,states=states[rows],maturity=score['scores'][rows],
            genes=core.panel(),quotas=np.bincount(U['labels'][rows],minlength=len(U['names'])),names=np.asarray(U['names']))
        common=np.intersect1d(ids0,ids)
        pb=p.mean(0)-p0.mean(0)
        znew=np.asarray(U['scores'][rows],dtype='f8');covnew=np.cov(znew,rowvar=False)
        distances=np.linalg.norm(znew[pa]-znew[pbidx],axis=1)
        # Fixed source-only random gene-pair variogram diagnostic, not target CSS.
        grng=np.random.default_rng(1301);gi=grng.integers(32285,size=20000);gj=grng.integers(32285,size=20000)
        keep=gi!=gj;gi=gi[keep];gj=gj[keep];ci=grng.choice(3000,500,replace=False)
        variogram_shift=[]
        for lo in range(0,len(gi),256):
            ii=gi[lo:lo+256];jj=gj[lo:lo+256]
            a0=np.sqrt(abs(p0[np.ix_(ci,ii)].astype(float)-p0[np.ix_(ci,jj)].astype(float))).mean(0)
            a1=np.sqrt(abs(p[np.ix_(ci,ii)].astype(float)-p[np.ix_(ci,jj)].astype(float))).mean(0)
            variogram_shift.extend((a1-a0)**2)
        record=dict(candidate=name,evidence_class='EXPLORATORY_NOT_SCORED',changed_source_cells=3000-len(common),
            original_donors_retained=len(common),unique_source_ids=len(set(ids)),fine_quotas_exact=True,
            pseudobulk_shift_L2=float(np.linalg.norm(pb)),changed_pseudobulk_genes=int(np.count_nonzero(pb)),
            nonzero_fraction=float(np.count_nonzero(p)/p.size),baseline_nonzero_fraction=float(np.count_nonzero(p0)/p0.size),
            largest_gene_fraction=float(np.expm1(p.astype('f8')).max()/10000),zero_support_preserved_per_donor=True,
            source_representation_covariance_shift_Fro=float(np.linalg.norm(covnew-cov0)),
            source_pair_distance_median_ratio=float(np.median(distances)/np.median(dist0)),
            source_pair_distance_q10_ratio=float(np.quantile(distances,.1)/np.quantile(dist0,.1)),
            source_covariance_min_eigenvalue=float(np.linalg.eigvalsh(covnew).min()),
            target_free_pair_variogram_shift_MSE=float(np.mean(variogram_shift)),target_free_pair_count=len(gi),
            matrix_SHA=digest(p),H5AD_SHA=sha(dest),CP10K_max_abs_error=iv['CP10K_max_abs_error'],
            official_score=None,hidden_E12_5_read=False,official_calls=0)
        risk.append(record)
        for state in sorted(set(states[rows])):
            m=states[rows]==state;b=states[rows0]==state
            lineages.append(dict(candidate=name,state=state,parent=core.parent_of(state),cells=int(m.sum()),
                mean_shift_L2=float(np.linalg.norm(p[m].mean(0)-p0[b].mean(0))),
                variance_shift_L2=float(np.linalg.norm(p[m].var(0)-p0[b].var(0))),
                replacements=int(m.sum())-len(np.intersect1d(ids[m],ids0[b])),
                biological_direction='SOURCE_ONLY_DEV_AGE_ORDER; INDEPENDENT_BIOLOGICAL_VALIDATION_ABSENT'))
        seal=dict(status='H5AD_ROUNDTRIP_PASS',created=now(),**record,integrity=iv,
            model_SHA=sha(ROOT/'models/H4_MATURITY.npz'),model_metadata_SHA=sha(ROOT/'models/H4_MATURITY.json'),
            training_seal_SHA=sha(ROOT/'models/H4_TRAINING_SEAL.json'),
            maturity_scores_SHA=sha(scorefile),generation_seal_SHA=sha(folder/'GENERATION_COMPLETE.json'),
            frontier_repair_seal_SHA=sha(repair) if repair.exists() else None,
            frozen_D3_model_SHA=sha(V8/'models/H4_D3.npz'),frozen_D3_metadata_SHA=sha(V8/'models/H4_D3.json'),
            gene_order_SHA=digest(core.panel()),source=U['binding'],source_lineage_SHA=sha(dest.with_suffix('.SOURCE_LINEAGE.npz')),
            packet_SHA=sha(path),champion_H5AD_SHA=CHAMP_SHA,champion_matrix_SHA=MATRIX_SHA,
            source_stages=[9.5,10.5],protocol_SHA=sha(ROOT/'configs/EXPERIMENT_PROTOCOL.json'))
        save(dest.with_suffix('.json'),seal)
        print('H4_ROUNDTRIP',name,record,flush=True);del data,read,back,p,a;gc.collect()
    table(ROOT/'evidence/H4_CANDIDATE_RISK.csv',risk);table(ROOT/'evidence/H4_STATE_CHANGE.csv',lineages)
    save(ROOT/'manifests/H4_GENERATION_DECISION.json',dict(created=now(),candidates=[r['candidate'] for r in risk],
        status='ACTUAL_NONIDENTITY_CANDIDATES_GENERATED' if risk else 'NOT_RUN_NO_ELIGIBLE_NONIDENTITY_SELECTOR',
        official_calls=0,source_only=True,no_e12_5_truth=True))
if __name__=='__main__':command();
if __name__=='__main__':
    with lock():main()
