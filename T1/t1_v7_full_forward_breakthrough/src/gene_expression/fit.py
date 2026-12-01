"""Two bounded, cutoff-legal all-gene residual forecasts; no evaluator imports."""
import os, sys, json, hashlib, resource, shutil, datetime, time, collections
from pathlib import Path
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'; sys.dont_write_bytecode=True
resource.setrlimit(resource.RLIMIT_AS,(24*1024**3,24*1024**3))
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src')); import core
FROZEN=ROOT.parent/'t1_forecast_joint_upgrade/independent_upgrade/models/EARLY_MULTI_FORWARD'
sys.path.insert(0,str(FROZEN/'src'))
import numpy as np
import train as frozen_train
from signals import design, predict, LINEAGES
OUT=ROOT/'experiments/C_gene_expression/run_C1'
VARIANTS=('gene_context_ridge32','module4_residual32','frozen_raw_earlyhead','zero','past_linear','residual_time_shuffled','gene_shuffled')
ALPHA=32.; RANK=4; SEED=712031
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p): return core.sha(p)
def event(name,**kw): print(json.dumps(dict(event=name,time=now(),**kw)),flush=True)
def savej(p,obj): core.json_out(p,obj)
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def source_data(cutoff):
    records=frozen_train.early_records(cutoff)
    assert records and all(r['stage']<=cutoff for r in records)
    rows=frozen_train.rows_from(records)
    assert not any('E10.5' in r['path'] or 'E12.5' in r['path'] for r in records)
    genes=load(Path(records[0]['path']))['genes'].astype(str)
    for r in records:
        with np.load(r['path'],allow_pickle=False) as z:np.testing.assert_array_equal(z['genes'],genes)
    return records,rows,genes
def grouped(rows):
    groups=collections.defaultdict(list)
    for r in rows:groups[(r['source'],float(r['stage']),int(r['state']))].append(r)
    out=[]
    for (s,t,k),rr in sorted(groups.items()):
        out.append(dict(source=s,stage=t,state=k,mean=np.mean([r['mean'] for r in rr],0),program=np.mean([r['program'] for r in rr],0),
            observed=np.logical_and.reduce([r['observed'] for r in rr]),cells=sum(r['cells'] for r in rr),samples=[r['sample'] for r in rr]))
    pools={}
    for s,t,_ in groups:
        if (s,t) in pools:continue
        gg=[r for r in out if r['source']==s and r['stage']==t]
        w=np.array([r['cells'] for r in gg],float);w/=w.sum()
        pools[(s,t)]=(sum(wi*r['mean'] for wi,r in zip(w,gg)),sum(wi*r['program'] for wi,r in zip(w,gg)))
    for r in out:
        m,p=pools[(r['source'],r['stage'])];r['context_mean']=r['mean']-m;r['context_program']=r['program']-p
    return out
def transitions(gg):
    pairs=[]
    for s in frozen_train.SOURCES:
        for k in range(9):
            z=sorted([r for r in gg if r['source']==s and r['state']==k],key=lambda r:r['stage'])
            for i,a in enumerate(z):
                for b in z[i+1:i+3]:
                    h=b['stage']-a['stage']
                    if h>2:continue
                    pairs.append(dict(a=a,b=b,h=h,source=s,state=k,origin=a['stage']))
    return pairs
def prefix_head(rows):
    tr=frozen_train.trajectory(rows,100.);ro=frozen_train.readout(rows,100.)
    return dict(model=tr,log_coef=ro['log_coef'],observed=ro['observed'],velocity_cap=frozen_train.prefix_velocity_cap(rows),latest=max(r['stage'] for r in rows),gate=np.ones(9,bool),kind='PREFIX_REFIT_FROZEN_RAW_ARCHITECTURE_ALPHA100')
def frozen_head(cutoff,records):
    d=FROZEN/'models/early_organogenesis'/f'cutoff_{cutoff:g}'
    f=json.loads((d/'FROZEN.json').read_text());assert sha(d/'CHECKPOINT.npz')==f['checkpoint_sha256']
    assert all(float(r['stage'])<=cutoff for r in records)
    expected={r['path']:r['sha256'] for r in records}
    assert expected==f['training_inputs'],'Frozen record binding differs from legal training set'
    ck=load(d/'CHECKPOINT.npz')
    return dict(model={k:ck['trajectory_'+k] for k in ('center','scale','intercept','coef')},log_coef=ck['log_coef'],
       observed=ck['observed'],velocity_cap=ck['velocity_cap'],latest=float(ck['latest_stage']),gate=ck['state_validation_contrasts']>=2,
       kind='EXACT_FROZEN_RAW_EARLYHEAD_BEFORE_LEGACY_CONFIDENCE_MIXTURE',checkpoint=str(d/'CHECKPOINT.npz'),checkpoint_sha256=f['checkpoint_sha256'])
def raw_velocity(head,t,k):
    t=min(float(t),head['latest']);xx=design([t-.0001,t+.0001],[k,k],[0,0])
    v=(predict(head['model'],xx)[1]-predict(head['model'],xx)[0])/.0002
    return (np.clip(v,-head['velocity_cap'],head['velocity_cap'])@head['log_coef'])*head['gate'][k]
def masks(rows):
    obs=np.logical_and.reduce([r['observed'] for r in rows]);yy=np.stack([r['mean'] for r in rows])
    mu=yy.mean(0);positive=mu[obs&(mu>0)]
    high=obs&(mu>np.quantile(positive,.75))
    # Variance is computed after removing each source's absolute gene mean.
    for s in frozen_train.SOURCES:
        ix=[i for i,r in enumerate(rows) if r['source']==s]
        if ix:yy[ix]-=yy[ix].mean(0)
    var=yy.var(0);ii=np.flatnonzero(obs);rank=ii[np.argsort(-var[ii],kind='stable')[:2000]]
    p2=np.zeros(len(obs),bool);p2[rank]=True
    return dict(fullgenes=obs,EXPR_HIGH=high,PANEL2000=p2)
def ridgefit(x,y,w,alpha=ALPHA):
    w=np.asarray(w,float);w=w/w.mean();xm=np.average(x,axis=0,weights=w);xs=np.sqrt(np.average((x-xm)**2,axis=0,weights=w));xs[xs<1e-5]=1
    z=(x-xm)/xs;ym=np.average(y,axis=0,weights=w)
    coef=np.linalg.solve((z.T*w)@z+alpha*np.eye(z.shape[1]),(z.T*w)@(y-ym))
    # A prior toward zero residual also shrinks the unpenalized intercept.
    ym*=len(w)/(len(w)+alpha)
    return dict(center=xm,scale=xs,intercept=ym,coef=coef)
def ridgepred(model,x):return ((x-model['center'])/model['scale'])@model['coef']+model['intercept']
def features(rr,h,kind,basis,indices):
    t=(np.array([r['stage'] for r in rr])-8)/2;h=np.asarray(h,float)
    state=np.eye(9)[[r['state'] for r in rr]]
    if kind=='gene':c=np.stack([r['context_program'] for r in rr])
    else:c=np.stack([r['context_mean'][indices] for r in rr])@basis
    return np.c_[t,h/2,h*h/4,state,c,c*h[:,None]/2,c*t[:,None]]
def learn(rows,head,tag):
    gg=grouped(rows);pairs=transitions(gg);assert len(pairs)>=4
    mm=masks(rows);obs=mm['fullgenes']&head['observed'];indices=np.flatnonzero(mm['PANEL2000'])
    cc=np.stack([r['context_mean'][indices] for r in gg])
    # Four modules from training specimens only; eigendecomposition is bounded by n_grouped.
    gram=cc@cc.T/max(1,len(indices));ev,u=np.linalg.eigh(gram);u=u[:,np.argsort(ev)[-RANK:][::-1]]
    basis=cc.T@u;norm=np.linalg.norm(basis,axis=0);basis/=np.maximum(norm,1e-12)
    aa=[p['a'] for p in pairs];hh=np.array([p['h'] for p in pairs]);states=np.array([p['state'] for p in pairs],int)
    vel=np.stack([(p['b']['mean']-p['a']['mean'])/p['h'] for p in pairs]);base=np.stack([raw_velocity(head,p['origin'],p['state']) for p in pairs])
    residual=vel-base;residual[:,~obs]=0
    counts=collections.Counter((p['source'],p['state']) for p in pairs);w=np.array([1/counts[(p['source'],p['state'])] for p in pairs]);w/=w.mean()
    xg=features(aa,hh,'gene',basis,indices);xm=features(aa,hh,'module',basis,indices)
    gene=ridgefit(xg,residual,w)
    # A second rank-four structure acts on temporal residual outputs, not only inputs.
    rr=residual[:,indices];eg,ug=np.linalg.eigh(rr@rr.T/max(1,len(indices)));ug=ug[:,np.argsort(eg)[-RANK:][::-1]]
    low=ug@(ug.T@residual);module=ridgefit(xm,low,w)
    gene_state=np.zeros((9,len(obs)));linear=np.zeros_like(gene_state);support=np.zeros(9,int)
    for k in range(9):
        ix=np.flatnonzero(states==k);support[k]=len(ix)
        if len(ix):
            gene_state[k]=.25*np.average(residual[ix]-low[ix],axis=0,weights=w[ix])*len(ix)/(len(ix)+8)
            vv=[]
            for s in frozen_train.SOURCES:
                zz=sorted([r for r in gg if r['source']==s and r['state']==k],key=lambda r:r['stage'])
                if len(zz)>=2:vv.append((zz[-1]['mean']-zz[-2]['mean'])/(zz[-1]['stage']-zz[-2]['stage']))
            if vv:linear[k]=np.mean(vv,0)
    linear[:,~obs]=0
    # Shuffle only the learned residual's temporal correspondence, preserving source/state.
    rng=np.random.default_rng(SEED);perm=np.arange(len(pairs))
    for key in counts:
        ix=np.array([i for i,p in enumerate(pairs) if (p['source'],p['state'])==key]);perm[ix]=rng.permutation(ix)
    shuffled=ridgefit(xg,residual[perm],w)
    result=dict(gene=gene,module=module,shuffled=shuffled,basis=basis,indices=indices,gene_state=gene_state,linear=linear,support=support,observed=obs,masks=mm,head=head,tag=tag,pairs=len(pairs),perm=perm,train_samples=len({r['sample'] for r in rows}),train_rows=len(rows))
    event('fit_complete',tag=tag,pairs=len(pairs),samples=result['train_samples'],observed_genes=int(obs.sum()),gene_features=xg.shape[1],module_features=xm.shape[1])
    return result
def prediction(model,rr,h,physical=True):
    h=np.asarray(h,float);heads=model['head'];k=np.array([r['state'] for r in rr])
    base=np.stack([raw_velocity(heads,r['stage'],r['state']) for r in rr])*h[:,None]
    xg=features(rr,h,'gene',model['basis'],model['indices']);xm=features(rr,h,'module',model['basis'],model['indices'])
    a=base+h[:,None]*ridgepred(model['gene'],xg)
    b=base+h[:,None]*(ridgepred(model['module'],xm)+model['gene_state'][k])
    sh=base+h[:,None]*ridgepred(model['shuffled'],xg)
    mask=np.stack([r['observed'] for r in rr])&model['observed'][None,:]&(model['support'][k,None]>0)
    pred=dict(gene_context_ridge32=a,module4_residual32=b,frozen_raw_earlyhead=base,zero=np.zeros_like(base),past_linear=model['linear'][k]*h[:,None],residual_time_shuffled=sh)
    for name,delta in pred.items():
        delta[~mask]=0
        if physical:delta[:]=np.maximum(delta,-np.stack([r['mean'] for r in rr]));delta[~mask]=0
    ii=np.flatnonzero(model['observed']);perm=np.random.default_rng(SEED+1).permutation(ii)
    shg=np.zeros_like(a);shg[:,ii]=pred['gene_context_ridge32'][:,perm];shg[~mask]=0
    # Gene-shuffle is a signed vector diagnostic: no clipping that would destroy norm matching.
    pred['gene_shuffled']=shg
    return pred,mask
def checkpoint(path,model,records):
    kw=dict(module_basis=model['basis'],module_gene_indices=model['indices'],state_gene_residual=model['gene_state'],past_linear_velocity=model['linear'],state_pair_support=model['support'],feature_mask=model['observed'],residual_time_permutation=model['perm'])
    for name in ('gene','module','shuffled'):
        kw.update({name+'_'+k:v for k,v in model[name].items()})
    for name,mask in model['masks'].items():kw['mask_'+name]=mask
    core.npz_out(path,**kw)
    savej(path.with_suffix('.json'),dict(path=str(path),sha256=sha(path),tag=model['tag'],pairs=model['pairs'],train_samples=model['train_samples'],train_rows=model['train_rows'],alpha=ALPHA,module_rank=RANK,training_inputs={r['path']:r['sha256'] for r in records},head={k:v for k,v in model['head'].items() if k in ('kind','latest','checkpoint','checkpoint_sha256')},no_evaluator_imported=True,code_sha256=sha(__file__)))
def origin_context(records,cutoff):
    rec=next(r for r in records if r['source']=='OFFICIAL_PAST' and float(r['stage'])==cutoff)
    data=load(rec['path']);counts=data['counts'].astype(float);weights=counts/counts.sum()
    pm=weights@data['mean'];pp=weights@data['program'];rr=[]
    for k in range(9):rr.append(dict(source='OFFICIAL_PAST',stage=cutoff,state=k,mean=data['mean'][k],program=data['program'][k],observed=data['observed'],context_mean=data['mean'][k]-pm,context_program=data['program'][k]-pp,cells=int(counts[k])))
    return rr,weights,rec
def export(model,records,genes,cutoff):
    rr,weights,rec=origin_context(records,cutoff)
    for window,h in ([('H1',1.),('H3',2.)] if cutoff==8.5 else [('H2',1.)]):
        pred,mask=prediction(model,rr,[h]*9);mask&=np.array([r['cells']>=30 for r in rr])[:,None]
        for variant,delta in pred.items():
            delta[~mask]=0;pooled=weights@delta;feature=model['observed']&rr[0]['observed'];pooled[~feature]=0
            origin_mean=weights@np.stack([r['mean'] for r in rr]);desired=origin_mean+pooled
            p=OUT/'packets'/window/(variant+'.npz')
            core.npz_out(p,delta_gene=pooled.astype('f4'),desired_mean=desired.astype('f4'),origin_mean=origin_mean.astype('f4'),feature_mask=feature,
                state_delta_gene=delta.astype('f4'),state_feature_mask=mask,state_weights=weights,state_names=np.array(LINEAGES),genes=genes,origin=np.array(cutoff),horizon=np.array(h),
                train_EXPR_HIGH=model['masks']['EXPR_HIGH'],train_PANEL2000=model['masks']['PANEL2000'],train_fullgenes=model['masks']['fullgenes'])
            assert pooled.shape==(32285,) and np.isfinite(pooled).all() and not np.any(pooled[~feature])
            savej(p.with_suffix('.seal.json'),dict(status='SEALED_BEFORE_DEVELOPMENT_VALIDATION',sealed_utc=now(),variant=variant,window=window,path=str(p),sha256=sha(p),
                checkpoint=str(OUT/'checkpoints'/f'cutoff_{cutoff:g}.npz'),checkpoint_sha256=sha(OUT/'checkpoints'/f'cutoff_{cutoff:g}.npz'),cutoff=cutoff,horizon=h,
                future_official_expression_read=False,no_H3_official9_5_training=(window=='H3'),official_calls=0,missing_mask_preserved=True,delta_l2=float(np.linalg.norm(pooled)),
                observed_genes=int(feature.sum()),nonzero_genes=int(np.count_nonzero(pooled)),origin_statistic_binding=rec,weights_scope='normalized known marker-lineage source counts; not all fine states',
                note='Frozen comparator is raw earlyhead before historical legacy/confidence mixing. Gene shuffle is a signed norm-matched diagnostic; desired_mean can be negative only for this negative control.'))
        event('window_sealed',window=window,variants=len(pred),origin=cutoff,horizon=h)
def fit_export():
    for cutoff in (8.5,9.5):
        event('waiting_common_numeric_lock',cutoff=cutoff)
        with core.numeric_lock():
            event('acquired_common_numeric_lock',cutoff=cutoff)
            records,rows,genes=source_data(cutoff);head=frozen_head(cutoff,records)
            model=learn(rows,head,f'cutoff_{cutoff:g}');checkpoint(OUT/'checkpoints'/f'cutoff_{cutoff:g}.npz',model,records);export(model,records,genes,cutoff)
        del model,rows;__import__('gc').collect()
    packets=[]
    for window in ('H1','H3','H2'):
        for v in VARIANTS:
            p=OUT/'packets'/window/(v+'.npz');s=p.with_suffix('.seal.json');ss=json.loads(s.read_text());assert sha(p)==ss['sha256']
            packets.append(dict(variant=v,window=window,filepath=str(p),seal_filepath=str(s),sha256=ss['sha256'],delta_field='delta_gene',mask_field='feature_mask',desired_mean_field='desired_mean',gene_field='genes',state_delta_field='state_delta_gene'))
    savej(OUT/'PACKETS_SEALED.json',dict(status='ALL_21_SEALED_BEFORE_VALIDATION',time=now(),packets=packets,validation_started=False))
    event('all_packets_ready',index=str(OUT/'PACKETS_SEALED.json'))
def metric(pred,truth,mask):
    ii=np.flatnonzero(mask);p=pred[ii];y=truth[ii]
    if len(ii)<3:return dict(n_genes=len(ii),MSE=None,cosine=None,sign=None,rank=None,topK_overlap=None)
    from scipy.stats import rankdata
    pn=float(np.linalg.norm(p));yn=float(np.linalg.norm(y));active=np.abs(y)>.01
    ra=rankdata(p);rb=rankdata(y);a=ra-ra.mean();b=rb-rb.mean();den=float(np.linalg.norm(a)*np.linalg.norm(b))
    kk=min(200,len(ii));topa=np.argsort(-np.abs(p),kind='stable')[:kk];topb=np.argsort(-np.abs(y),kind='stable')[:kk]
    return dict(n_genes=len(ii),MSE=float(np.mean((p-y)**2)),cosine=float(p@y/(pn*yn)) if pn*yn>0 else 0.,sign=float(np.mean(np.sign(p[active])==np.sign(y[active]))) if active.any() else None,rank=float(a@b/den) if den>0 else 0.,topK_overlap=len(set(topa)&set(topb))/kk,topK=kk)
def validate():
    assert (OUT/'PACKETS_SEALED.json').exists(),'All future packets must be sealed first'
    event('validation_waiting_common_lock')
    with core.numeric_lock():
        records,rows,genes=source_data(9.5);metrics=[];folds=[]
        # Five prespecified rolling cuts; every diagnostic target is external, not official.
        for origin in (7.5,7.75,8.0,8.25,8.5):
            train=[r for r in rows if r['stage']<=origin];prefix_records=[r for r in records if r['stage']<=origin]
            if len({r['stage'] for r in train})<2:continue
            gg=grouped(train);test=[]
            for s in frozen_train.SOURCES:
                if s=='OFFICIAL_PAST':continue
                z=sorted({r['stage'] for r in rows if r['source']==s and origin<r['stage']<=9.5})
                if not z:continue
                target=z[0]
                for k in range(9):
                    aa=[r for r in gg if r['source']==s and r['state']==k and r['stage']<=origin]
                    vv=[r for r in rows if r['source']==s and r['state']==k and r['stage']==target]
                    if aa and vv:
                        a=max(aa,key=lambda r:r['stage']);test.append((a,vv,target))
            if not test or len(transitions(gg))<4:continue
            head=frozen_head(8.5,prefix_records) if origin==8.5 else prefix_head(train)
            model=learn(train,head,f'rolling_{origin:g}')
            checkpoint(OUT/'validation_checkpoints'/f'origin_{origin:g}.npz',model,prefix_records)
            rr=[x[0] for x in test];hh=[x[2]-x[0]['stage'] for x in test];pred,pmask=prediction(model,rr,hh)
            for i,(a,vv,target) in enumerate(test):
                for v in vv:
                    assert v['stage']>max(r['stage'] for r in train) and v['sample'] not in {r['sample'] for r in train}
                    truth=v['mean']-a['mean'];observed=v['observed']&a['observed']&model['observed']
                    for variant,dd in pred.items():
                        for mn,mm in model['masks'].items():
                            value=metric(dd[i],truth,observed&mm)
                            metrics.append(dict(fold_origin=origin,target=target,anchor_stage=a['stage'],horizon=target-a['stage'],source=v['source'],sample=v['sample'],state=LINEAGES[v['state']],variant=variant,mask=mn,head_kind=head['kind'],training_latest=max(r['stage'] for r in train),**value))
            folds.append(dict(origin=origin,train_samples=len({r['sample'] for r in train}),train_rows=len(train),pairs=model['pairs'],target_samples=len({v['sample'] for _,vv,_ in test for v in vv}),contrasts=sum(len(vv) for _,vv,_ in test),frozen_comparison=head['kind'],targets_excluded_from_all_fits=True))
            event('rolling_validation_complete',origin=origin,contrasts=folds[-1]['contrasts'])
        core.table(OUT/'VALIDATION_PER_SPECIMEN_STATE.csv',metrics)
        summaries=[]
        # Macro-average specimens first, then sources: state abundance does not create replication.
        for variant in VARIANTS:
            for mask in ('fullgenes','EXPR_HIGH','PANEL2000'):
                selected=[r for r in metrics if r['variant']==variant and r['mask']==mask]
                item=dict(variant=variant,mask=mask,contrasts=len(selected),specimens=len({r['sample'] for r in selected}),sources=len({r['source'] for r in selected}))
                for key in ('MSE','cosine','sign','rank','topK_overlap'):
                    bysample=collections.defaultdict(list)
                    for r in selected:
                        if r[key] is not None:bysample[(r['source'],r['sample'])].append(r[key])
                    bysource=collections.defaultdict(list)
                    for (s,sp),vv in bysample.items():bysource[s].append(float(np.mean(vv)))
                    item[key]=float(np.mean([np.mean(v) for v in bysource.values()])) if bysource else None
                summaries.append(item)
        core.table(OUT/'VALIDATION_SUMMARY.csv',summaries)
        savej(OUT/'VALIDATION.json',dict(status='COMPLETED_REAL_ROLLING_FORWARD',time=now(),folds=folds,summary=summaries,metrics_scope='Development-only, within-study temporal contrasts; not official four metrics',
            limitations=['Model architecture and source studies have prior development history.','GSE205117 sample/capture embryo independence unresolved; no longitudinal specimen pairing.','Five rolling folds share training specimens; correlated development evidence, no new independent study.','Frozen comparison uses prefix-refitted raw architecture below 8.5, exact raw frozen checkpoint at 8.5; not historical final legacy/confidence mixture.','All genes/masks/modules/features fitted from each training prefix only; target mean used only in scoring.','H1/H3 sealed before reading 9.5 training inputs; no H3 official9.5 fit.'],official_calls=0,hidden_E12_5_read=False,no_hyperparameter_scan=True,code_sha256=sha(__file__)))
        event('validation_done',rows=len(metrics),summary=str(OUT/'VALIDATION_SUMMARY.csv'))
def checks():
    with core.numeric_lock():
        pp=json.loads((OUT/'PACKETS_SEALED.json').read_text());checks=[]
        for p in pp['packets']:
            z=load(p['filepath']);assert sha(p['filepath'])==p['sha256'];assert z['delta_gene'].shape==(32285,) and z['feature_mask'].dtype==bool
            assert np.isfinite(z['delta_gene']).all() and np.all(z['delta_gene'][~z['feature_mask']]==0)
            np.testing.assert_allclose(z['delta_gene'],z['state_weights']@z['state_delta_gene'],atol=2e-7,rtol=2e-5)
            np.testing.assert_allclose(z['desired_mean'],z['origin_mean']+z['delta_gene'],atol=2e-7,rtol=2e-5)
            checks.append(dict(variant=p['variant'],window=p['window'],sha256=p['sha256'],delta_l2=float(np.linalg.norm(z['delta_gene'])),genes=int(z['feature_mask'].sum()),nonzero=int(np.count_nonzero(z['delta_gene']))))
        h1=load(OUT/'packets/H1/gene_context_ridge32.npz');h3=load(OUT/'packets/H3/gene_context_ridge32.npz')
        assert float(h1['origin'])==float(h3['origin'])==8.5
        s1=json.loads((OUT/'packets/H1/gene_context_ridge32.seal.json').read_text());s3=json.loads((OUT/'packets/H3/gene_context_ridge32.seal.json').read_text());assert s1['checkpoint_sha256']==s3['checkpoint_sha256']
        savej(OUT/'CHECKS.json',dict(status='PASS',time=now(),packets=checks,H1_H3_same_8_5_training_checkpoint=True,all_packets_hash_verified=True,allgene_masks_preserved=True,BLAS_threads=1,AS_GiB=24,disk_floor_GiB=10,numeric_lock=str(ROOT/'logs/numeric.lock'),max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,official_calls=0))
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=('fit','validate','check','all'),default='all');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.phase in ('fit','all'):fit_export()
    if args.phase in ('validate','all'):validate()
    if args.phase in ('check','all'):checks()
