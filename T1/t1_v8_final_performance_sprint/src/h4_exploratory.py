"""Legal origin10.5 exploration; no E12.5 target loader or scoring."""
from v8lib import *
def main():
 import importlib.util
 import anndata as ad
 protocol=R/'configs/H4_PROTOCOL.json'
 if not protocol.exists():core.json_out(protocol,dict(scope='EXPLORATORY_ONLY',frozen_before_generation=True,origin=10.5,past=9.5,target=12.5,fit='Exact V7 source-only D3 algorithm, zero drift, no horizon retuning',rank_extension='Same V7 supported-only parent rank; H4 frozen endpoint parameters only; no transplantation of H2_ALPHA_L1',B1_caveat='H3 ranks neutral; source-composition signal is development evidence only',combined='Do not generate B1_D3 if H3 adds only closure or lacks gain over strongest baseline',sources='official9.5,10.5; frozenH4B1 legal14.5prior parameter only',perturbation=dict(selected_gene_linear_multiplier_noise_SD=.01,seed=884,restore_selected_panel_mass=True),official_calls=0,hidden_truth_read=False))
 binding=json.loads((R/'manifests/H4_ASSET_BINDING.json').read_text())
 with core.numeric_lock():
  x,labels,ids,source=core.official(10.5);labels=np.asarray(labels).astype(str);ids=np.asarray(ids).astype(str);m=fresh('H4')
  basepath=R/'predictions/H4';links=[]
  for key,alias in [('FULL_FORWARD','H4_FULL_FROZEN'),('H4_EMIT_TOPK','H4_TOPK_FROZEN')]:
   v=binding['assets'][key];p=Path(v['h5ad']['path']);assert core.sha(p)==v['h5ad']['sha256'];rows=np.asarray(v['rows'],int);expected=x[rows].toarray().astype('f4');old=ad.read_h5ad(p);actual=old.X.toarray() if sparse.issparse(old.X) else np.asarray(old.X)
   assert np.array_equal(expected,actual),key
   link=basepath/(alias+'.h5ad')
   if not link.exists():link.symlink_to(p)
   links.append(dict(candidate=alias,status='REUSED',path=str(link),target=str(p),SHA256=core.sha(p),source_rows_exact=True,source_SHA=source['sha256'],source_trace_SHA=v['trace']['sha256']))
  core.json_out(R/'manifests/H4_FROZEN_BASELINES.json',links)
  rows=core.canonical(binding['assets']['FULL_FORWARD']['rows'],ids);raw=x[rows];labs=labels[rows];src=raw.toarray().astype('f4')
  p,tr=emit(m,raw,labs,window='H4');packet('H4','H4_D3_EXPLORATORY',p,rows,ids[rows],dict(calibration=tr,source_SHA=source['sha256'],training_stages=[9.5,10.5],historical_signal='H2 D318/18; H3 exact algorithm no past support, not proven two-day generalization',protocol_SHA=core.sha(protocol),source_anchor='exact FULL_SOURCE_ROWS'))
  # Explicit H4 B1 extension; no ALPHA_L1 quota or H2 target enters.
  spec=importlib.util.spec_from_file_location('v7_composition_models',V7/'src/composition/models.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
  cp=binding['old_B1_H4']['possible_frozen_signal']['checkpoint'];assert core.sha(cp['path'])==cp['sha256'];ck=core.arrays(cp['path'])
  names=sorted(set(labels));caps=np.asarray([(labels==n).sum() for n in names]);srcparent,_=mod.parent_counts(names,caps);alph=[];ok=[]
  mapping={'CM':2,'Endocardium':3,'Endothelial':3,'Blood':4,'NCC':5,'Epithelium':6,'Endoderm':6,'Hepatocyte':6,'Epicardium':7,'ST':7,'Macrophage':None}
  for parent in mod.PARENTS:
   mask=(ck['source_broad']==mapping[parent])&ck['speed_supported'] if mapping[parent] is not None else np.zeros(len(ck['alpha']),bool);a=ck['alpha'][mask];w=ck['source_counts'][mask]
   alph.append(float(a[0]) if len(a) and np.all(a==a[0]) else float(np.average(a,weights=w)) if len(a) else .5);ok.append(bool(len(a)))
  rank=mod.rank_log_multiplier(alph,ok);pp=mod.rank_prior(mod.norm(srcparent),alph,ok);q=core.allocate(mod.quota_mass(names,caps,pp),caps,3000)
  weightpath=Path(binding['old_B1_H4']['source_row_inputs']['wf'].split('::')[0]);weight=core.arrays(weightpath)['solver_weights'];nameidx={n:i for i,n in enumerate(names)};il=np.array([nameidx[n] for n in labels]);U=dict(names=names,quotas=q,wf=weight,labels=il,ids=ids)
  br=core.topk(U,q);bp=x[br].toarray().astype('f4');packet('H4','H4_B1_EXPLORATORY',bp,br,ids[br],dict(extension='SUPPORTED_ONLY_TIE_PRESERVING_PARENT_RANK',checkpoint_SHA=cp['sha256'],weight_SHA=core.sha(weightpath),parent_order=list(mod.PARENTS),parent_alpha=alph,supported=ok,rank_log_multiplier=rank.tolist(),rank_nonzero_count=int(np.count_nonzero(rank)),state_names=names,quotas=q.tolist(),warning='Exploration only; H3 B1 was rank-neutral; no independent evidence of rank dynamics',protocol_SHA=core.sha(protocol)))
  # Source perturbation: selected-panel zero-support preserving and mass fixed.
  noisy=src.copy();f=m['features'];rng=np.random.default_rng(884);linear=np.expm1(noisy[:,f].astype(float));mass=linear.sum(1);linear*=np.exp(rng.normal(0,.01,linear.shape));linear*=np.divide(mass,linear.sum(1),out=np.ones(len(mass)),where=linear.sum(1)>0)[:,None];noisy[:,f]=np.log1p(linear).astype('f4');yn,nt=emit(m,noisy,labs,window='H4')
  sensitivity=dict(input_RMS=float(np.sqrt(np.mean((noisy-src)**2))),output_RMS=float(np.sqrt(np.mean((yn-p)**2))),pseudobulk_change_L2=float(np.linalg.norm(yn.mean(0)-p.mean(0))),source_only=True)
  sensitivity['RMS_amplification']=sensitivity['output_RMS']/max(sensitivity['input_RMS'],1e-30)
  core.json_out(R/'evidence/H4_PERTURBATION_STABILITY.json',sensitivity)
  allrisks=[];staterisks=[]
  for name,z,zrows in [('H4_D3_EXPLORATORY',p,rows),('H4_B1_EXPLORATORY',bp,br)]:
   mu=z.mean(0);baseline=src.mean(0);ilabels=labels[zrows];sourceown=x[zrows].toarray().astype('f4');dm=mu-baseline
   # A rank8 common origin basis; zero-support and unchanged-gene checks.
   a=(src[:,f]-src[:,f].mean(0))/m['scale']@m['basis'].T;b=(z[:,f]-z[:,f].mean(0))/m['scale']@m['basis'].T;ca=np.cov(a,rowvar=False);cb=np.cov(b,rowvar=False)
   freq=np.expm1(z).max(1)/10000
   allrisks.append(dict(candidate=name,evidence_class='EXPLORATORY',cells=len(z),unique_source_anchors=len(set(ids[zrows])),expression_changed_cells_vs_own_anchors=int(np.any(z!=sourceown,axis=1).sum()),donor_set_replacements_vs_FULL=len(set(zrows)-set(rows)),pseudobulk_shift_vs_FULL_L2=float(np.linalg.norm(dm)),pseudobulk_shift_vs_source_L2=float(np.linalg.norm(mu-np.asarray(x.mean(0)).ravel())),source_quota_L1_vs_FULL=float(sum(abs(int((ilabels==s).sum())-int((labs==s).sum())) for s in set(labels))/3000),rank8_covariance_shift_Fro=float(np.linalg.norm(cb-ca)),rank8_cov_min_eigen=float(np.linalg.eigvalsh(cb).min()),unique_expression_patterns=len(set(hashlib.sha256(a.tobytes()).digest() for a in z)),max_log_expression=float(z.max()),fraction_cells_one_gene_gt20pctCP10K=float((freq>.2).mean()),support_zeros_equal_own_anchors=bool(np.array_equal(z==0,sourceown==0)),CP10K_max_abs_error=core.integrity(z,ids[zrows])['CP10K_max_abs_error'],known_E12_5_metrics='UNKNOWN_NOT_SCORED'))
   for state in sorted(set(ilabels)):
    ix=np.flatnonzero(ilabels==state);a=sourceown[np.ix_(ix,f)];b=z[np.ix_(ix,f)];staterisks.append(dict(candidate=name,state=state,cells=len(ix),parent=core.parent_of(state),mean_shift_L2=float(np.linalg.norm(b.mean(0)-a.mean(0))),variance_shift_L2=float(np.linalg.norm(b.var(0)-a.var(0))),source_anchors='current authorized E10.5',target_access=False))
  core.table(R/'evidence/H4_CANDIDATE_RISK.csv',allrisks);core.table(R/'evidence/H4_STATE_RISK.csv',staterisks)
 for name in ('H4_D3_EXPLORATORY','H4_B1_EXPLORATORY'):h5ad(R/'predictions/H4'/(name+'.npz'),'H4')
 core.json_out(R/'manifests/H4_GENERATION_COMPLETE.json',dict(status='EXECUTED',evidence_class='EXPLORATORY',candidates=['H4_D3_EXPLORATORY','H4_B1_EXPLORATORY'],combined='NOT_RUN_UNLESS_H3_PROVES_INCREMENTAL_D3',official_calls=0,hidden_target_read=False))
if __name__=='__main__':main()
