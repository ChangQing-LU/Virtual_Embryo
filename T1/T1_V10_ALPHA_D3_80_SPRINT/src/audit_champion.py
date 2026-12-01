from common import *
import anndata as ad
from scipy.spatial.distance import pdist
def main():
    old=Y/'t1_alpha_d3_h4_official_20261123';seal=json.loads((ROOT/'champion/GENERATION_SEAL.json').read_text())
    champion=ROOT/'champion/ALPHA_L1_D3_H4_EXPLORATORY.h5ad'
    assert sha(champion)==seal['h5ad_SHA256']=='687aeca099a9add3f1b4d0c24aabbc2689e2cc1e9678e6079c70121601205287'
    result=json.loads((ROOT/'champion/RESULT.json').read_text());assert result['official_scores']['headline']==72.7578
    binding=json.loads((V8/'manifests/H4_ASSET_BINDING.json').read_text())
    paths={'FULL':Path(binding['assets']['FULL_FORWARD']['h5ad']['path']),
        'V8_D3':V8/'predictions/H4/H4_D3_EXPLORATORY.h5ad','ALPHA_D3':champion}
    rows={'FULL':np.asarray(binding['assets']['FULL_FORWARD']['rows']),
        'V8_D3':core.arrays(V8/'predictions/H4/H4_D3_EXPLORATORY.npz')['rows'],
        'ALPHA_D3':core.arrays(ROOT/'champion/SOURCE_LINEAGE.npz')['rows']}
    U=unit('H4');labels=U['raw_labels'];ids=U['ids'];panel=core.panel();m=read_model('H4');f=m['features']
    stats={};fp={};bygene=[];state=[]
    for name,path in paths.items():
        data=ad.read_h5ad(path);np.testing.assert_array_equal(np.asarray(data.var_names,str),panel)
        p=data.X.toarray() if sparse.issparse(data.X) else np.asarray(data.X)
        # H5AD rows follow their own exact trace, including noncanonical FULL.
        rr=rows[name];labs=labels[rr];anchor=U['x'][rr].toarray().astype('f4')
        iv=core.integrity(p,ids[rr]);mean=p.mean(0);var=p.var(0)
        z=(p[:,f]-m['center'])/m['scale']@m['basis'].T;cov=np.cov(z,rowvar=False)
        sub=np.random.default_rng(101).choice(len(p),512,False);dist=pdist(z[sub])
        fingerprint=dict(path=str(path),h5ad_SHA=sha(path),matrix_SHA=digest(p),source_ID_set_SHA=digest(np.sort(ids[rr])),
            shape=list(p.shape),integrity=iv,nonzero_fraction=float(np.count_nonzero(p)/p.size),
            unique_expression_patterns=len({hashlib.sha256(a.tobytes()).digest() for a in p}),
            changed_cells_vs_own_anchor=int(np.any(p!=anchor,axis=1).sum()),
            own_anchor_shift_L2=float(np.linalg.norm(mean-anchor.mean(0))),
            distance_quantiles=np.quantile(dist,[.1,.5,.9]).tolist(),states=sorted(set(labs)))
        if name=='ALPHA_D3':assert fingerprint['matrix_SHA']==seal['matrix_SHA']
        fp[name]=fingerprint;stats[name]=dict(mean=mean,var=var,cov=cov)
        for s in sorted(set(labs)):
            ix=np.flatnonzero(labs==s);sub=p[np.ix_(ix,f)]
            state.append(dict(model=name,state=s,parent=core.parent_of(s),quota=len(ix),capacity=int((labels==s).sum()),
                variance_panel_sum=float(sub.var(0).sum()),pseudobulk_panel_L2=float(np.linalg.norm(sub.mean(0)))))
        del p,anchor,data
    contrasts=[]
    for a,b in [('FULL','V8_D3'),('V8_D3','ALPHA_D3'),('FULL','ALPHA_D3')]:
        la=labels[rows[a]];lb=labels[rows[b]];pa=np.array([core.parent_of(s) for s in la]);pb=np.array([core.parent_of(s) for s in lb])
        contrasts.append(dict(before=a,after=b,source_ID_overlap=len(set(ids[rows[a]])&set(ids[rows[b]])),
            fine_quota_L1=sum(abs(int((la==s).sum())-int((lb==s).sum())) for s in set(labels))/3000,
            parent_quota_L1=sum(abs(int((pa==s).sum())-int((pb==s).sum())) for s in set(pa)|set(pb))/3000,
            pseudobulk_shift_L2=float(np.linalg.norm(stats[b]['mean']-stats[a]['mean'])),
            allgene_variance_shift_L2=float(np.linalg.norm(stats[b]['var']-stats[a]['var'])),
            rank8_covariance_shift_Fro=float(np.linalg.norm(stats[b]['cov']-stats[a]['cov'])),
            changed_state_coverage=len(set(la)^set(lb)),
            attribution='Descriptive; alpha quota, selected cell identities and D3 anchor realization change jointly. Official score gain not causally isolated.'))
    for j,g in enumerate(panel):bygene.append(dict(gene=g,**{n+'_mean':float(stats[n]['mean'][j]) for n in stats},
        delta_ALPHA_vs_D3=float(stats['ALPHA_D3']['mean'][j]-stats['V8_D3']['mean'][j]),D3_edited=bool(j in set(f))))
    table(ROOT/'evidence/CHAMPION_DIFFERENCE_ANALYSIS.csv',contrasts);table(ROOT/'evidence/CHAMPION_STATE_QUOTAS.csv',state)
    table(ROOT/'evidence/CHAMPION_GENE_PSEUDOBULK.csv',bygene);save(ROOT/'manifests/BASELINE_FINGERPRINTS.json',fp)
    save(ROOT/'manifests/CHAMPION_PROVENANCE.json',dict(seal=seal,official_receipt=result,immutable_champion_copy=str(champion),
        original_generation_source=str(old/'src/generate.py'),original_generation_SHA=sha(old/'src/generate.py'),
        frozen_D3_checkpoint={str(p):sha(p) for p in (V8/'models/H4_D3.npz',V8/'models/H4_D3.json')},
        original_inputs=seal['model_inputs'],local_gene_order_verified=True,readback_matrix_verified=True,
        noncausal_attribution='Difference between official files is observed; no claim all +1.6717 is alpha-only.',
        source_admission='Existing official p3 E10.5 source contract enforced by core.official; inherited frozen E14.5 checkpoint prior.',
        hidden_truth_read=False,official_calls=0))
    print('CHAMPION_AUDIT_PASS',contrasts,flush=True)
if __name__=='__main__':
    with lock():main()
