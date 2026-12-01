"""Historical evaluation diagnostics only. Never imported by candidate generation."""
from common import *
from scipy.spatial.distance import cdist
from sklearn.utils.extmath import randomized_svd
sys.path.insert(0,str(V7/'src'))
from evaluation import load
def variogram(p,rows,i,j):
    out=np.empty(len(i),float)
    for lo in range(0,len(i),256):
        ix=slice(lo,lo+256)
        out[ix]=np.sqrt(np.abs(p[np.ix_(rows,i[ix])].astype(float)-p[np.ix_(rows,j[ix])].astype(float))).mean(0)
    return out
def mmd(a,b,gamma):
    aa=cdist(a,a,'sqeuclidean');bb=cdist(b,b,'sqeuclidean');ab=cdist(a,b,'sqeuclidean');parts=[]
    for scale in (.25,.5,1,2,4):
        x=np.exp(-gamma*scale*aa);np.fill_diagonal(x,0)
        y=np.exp(-gamma*scale*bb);np.fill_diagonal(y,0)
        parts.append(float(x.sum()/(len(a)*(len(a)-1))+y.sum()/(len(b)*(len(b)-1))-2*np.exp(-gamma*scale*ab).mean()))
    return parts
def weighted_mmd(a,b,wa,wb,gamma):
    wa=wa/wa.sum();wb=wb/wb.sum();aa=cdist(a,a,'sqeuclidean');bb=cdist(b,b,'sqeuclidean');ab=cdist(a,b,'sqeuclidean');parts=[]
    for scale in (.25,.5,1,2,4):
        x=np.exp(-gamma*scale*aa);np.fill_diagonal(x,0)
        y=np.exp(-gamma*scale*bb);np.fill_diagonal(y,0)
        parts.append(float(wa@x@wa/(1-wa@wa)+wb@y@wb/(1-wb@wb)-2*wa@np.exp(-gamma*scale*ab)@wb))
    return float(np.mean(parts))
def run(window):
    folder=ROOT/'experiments'/window;assert (folder/'GENERATION_COMPLETE.json').exists()
    U=unit(window);model=read_model(window);original=model['features'];G=32285
    space=core.arrays(folder/'SOURCE_SPACE.npz');f=space['features'];extra=np.setdiff1d(f,original)
    panel_orig=np.zeros(G,bool);panel_orig[original]=True;panel_extra=np.zeros(G,bool);panel_extra[extra]=True
    # Broad module labels are fitted only from origin-source loadings.
    modules=np.full(G,-1,int);modules[f]=np.abs(space['axes'][:8]).argmax(0)
    originmean=np.asarray(U['x'].mean(0)).ravel();order=np.argsort(-originmean,kind='stable');expression=np.full(G,2,int)
    expression[order[:G//3]]=0;expression[order[G//3:2*G//3]]=1
    scorer=load(window,'S1');t=scorer.target_data(0);i,j=t['i'],t['j']
    categories={'ALL':np.ones(len(i),bool),'D3_PANEL_BOTH':panel_orig[i]&panel_orig[j],
        'D3_PANEL_CROSS':panel_orig[i]^panel_orig[j],'D3_PANEL_OUTSIDE':~panel_orig[i]&~panel_orig[j],
        'EXTENDED_BOTH':panel_extra[i]&panel_extra[j],'EXTENDED_TOUCH':panel_extra[i]|panel_extra[j],
        'HIGH_EXPR_BOTH':(expression[i]==0)&(expression[j]==0),'LOW_EXPR_BOTH':(expression[i]==2)&(expression[j]==2),
        'SAME_TRAIN_MODULE':(modules[i]>=0)&(modules[i]==modules[j]),
        'DIFFERENT_TRAIN_MODULE':(modules[i]>=0)&(modules[j]>=0)&(modules[i]!=modules[j])}
    base=core.arrays(folder/'BASE.npz')['prediction'];bv=variogram(base,t['cr'],i,j);css=[]
    paths=[p for p in sorted(folder.glob('*.npz')) if p.with_suffix('.json').exists() and 'prediction_SHA' in json.loads(p.with_suffix('.json').read_text())]
    for path in paths:
        a=core.arrays(path);p=a['prediction'];vv=variogram(p,t['cr'],i,j);err=(vv-t['vb'])**2
        for category,mask in categories.items():
            if not mask.any():continue
            css.append(dict(window=window,candidate=path.stem,pair_group=category,pairs=int(mask.sum()),
                pair_fraction=float(mask.mean()),CSS=float(err[mask].mean()),baseline_CSS=float(((bv-t['vb'])**2)[mask].mean()),
                delta_CSS=float((err-(bv-t['vb'])**2)[mask].mean()),
                unique_gene_coverage=len(set(i[mask])|set(j[mask])),random_pairs_SHA=digest(np.c_[i,j]),
                evidence='DEV historical target; group definitions from source only'))
    table(ROOT/'evidence'/f'CSS_VARIogram_ANALYSIS_{window}.csv',css)
    # Independent source-fitted proxy space, evaluated on historical target only after generation seal.
    stage=core.WINDOWS[window]['target'];xt,lt,it,bt=core.official(stage)
    source_scores=space['scores'];rng=np.random.default_rng(936)
    sr=rng.choice(len(source_scores),512,False);dist=cdist(source_scores[sr],source_scores[sr],'sqeuclidean')
    gamma=1/(np.median(dist[dist>0])+1e-9)
    targetrows=np.sort(rng.choice(xt.shape[0],min(2000,xt.shape[0]),False))
    target=((xt[targetrows][:,f].toarray()-space['center'])/space['scale'])@space['axes'].T
    targetparent=np.array([core.parent_of(s) for s in np.asarray(lt,str)[targetrows]])
    cross=None
    if core.WINDOWS[window]['origin']==9.5:
        # Independent coordinate choice fit only to the other legal past source.
        xp,_,_,pb=core.official(8.5);pr=np.sort(np.random.default_rng(517).choice(xp.shape[0],min(1536,xp.shape[0]),False))
        pa=xp[pr][:,f].toarray().astype(float);pc=pa.mean(0);ps=np.maximum(pa.std(0),.2)
        _,_,pv=randomized_svd((pa-pc)/ps,n_components=16,n_iter=2,random_state=517)
        pz=(pa[:512]-pc)/ps@pv.T;pd=cdist(pz,pz,'sqeuclidean');pg=1/(np.median(pd[pd>0])+1e-9)
        pt=(xt[targetrows][:,f].toarray()-pc)/ps@pv.T
        cross=dict(center=pc,scale=ps,axes=pv,target=pt,gamma=pg,source=pb)
    proxy=[];decomp=[];oracle_decomp=[]
    for path in paths:
        arr=core.arrays(path);p=arr['prediction'];rr=arr['rows'];zp=((p[:,f]-space['center'])/space['scale'])@space['axes'].T
        ix=np.random.default_rng(0).choice(len(p),2000,False)
        for rank in (8,16):
            parts=mmd(zp[ix,:rank],target[:,:rank],gamma)
            proxy.append(dict(window=window,candidate=path.stem,space=f'ORIGIN_TRAIN_ONLY_PCA{rank}',MMD2=float(np.mean(parts)),
                **{f'MMD_scale{k}':value for k,value in zip((.25,.5,1,2,4),parts)},gamma_source_fitted=gamma,
                feature_genes=len(f),target_expression_used_for_fit=False,target_expression_used_for_evaluation=True))
        if cross is not None:
            zcross=(p[:,f]-cross['center'])/cross['scale']@cross['axes'].T
            parts=mmd(zcross[ix],cross['target'],cross['gamma'])
            proxy.append(dict(window=window,candidate=path.stem,space='LEGAL_PAST_ONLY_PCA16',MMD2=float(np.mean(parts)),
                **{f'MMD_scale{k}':value for k,value in zip((.25,.5,1,2,4),parts)},gamma_source_fitted=cross['gamma'],
                feature_genes=len(f),target_expression_used_for_fit=False,target_expression_used_for_evaluation=True))
        labs=np.array([core.parent_of(s) for s in U['raw_labels'][rr]])
        if path.stem=='BASE':
            source_labels=labs[ix];shared=sorted(set(source_labels)&set(targetparent))
            sa=np.array([s in shared for s in source_labels]);sb=np.array([s in shared for s in targetparent])
            aa=zp[ix][sa];bb=target[sb];al=source_labels[sa];bl=targetparent[sb]
            weights=np.zeros(len(aa));aligned=aa.copy()
            for parent in shared:
                qtarget=float((bl==parent).mean());mask=al==parent;weights[mask]=qtarget/max(mask.sum(),1)
                aligned[mask]+=bb[bl==parent].mean(0)-aa[mask].mean(0)
            for diagnostic,zz,ww in [('PREDICTED_SHARED_SUPPORT',aa,np.ones(len(aa))),
                ('ORACLE_COMPOSITION_DIAGNOSTIC_ONLY',aa,weights),
                ('ORACLE_CENTROID_DIAGNOSTIC_ONLY',aligned,np.ones(len(aa)))]:
                oracle_decomp.append(dict(window=window,diagnostic=diagnostic,MMD2=weighted_mmd(zz,bb,ww,np.ones(len(bb)),gamma),
                    source_retained_fraction=float(sa.mean()),target_retained_fraction=float(sb.mean()),
                    target_statistics_used=True,role='ERROR_DECOMPOSITION_ONLY_NOT_A_CANDIDATE',
                    prediction_written=False,fit_used_in_any_predictor=False,space='SOURCE_TRAIN_ONLY_PCA16',
                    estimator='weighted diagonal-excluded five-scale MMD; nonadditive diagnostic, not official scorer'))
        for parent in sorted(set(labs)&set(targetparent)):
            a=np.flatnonzero(labs==parent);b=np.flatnonzero(targetparent==parent)
            if min(len(a),len(b))<8:continue
            a=a[:min(256,len(a))];b=b[:min(256,len(b))]
            parts=mmd(zp[a],target[b],gamma)
            decomp.append(dict(window=window,candidate=path.stem,parent=parent,predicted_cells=int((labs==parent).sum()),
                target_eval_cells=int((targetparent==parent).sum()),predicted_share=float((labs==parent).mean()),
                target_eval_share=float((targetparent==parent).mean()),conditional_MMD2=float(np.mean(parts)),
                centroid_squared_error=float(np.sum((zp[a].mean(0)-target[b].mean(0))**2)),
                variance_L2_error=float(np.linalg.norm(zp[a].var(0)-target[b].var(0))),
                limitation='Parent labels only; cell sampling measurement, not independent biological units; nonadditive diagnostics'))
    table(ROOT/'evidence'/f'SOURCE_PCA_PROXIES_{window}.csv',proxy)
    table(ROOT/'evidence'/f'MMD_ERROR_DECOMPOSITION_{window}.csv',decomp)
    table(ROOT/'evidence'/f'MMD_ORACLE_DIAGNOSTIC_{window}.csv',oracle_decomp)
    save(ROOT/'evidence'/f'DIAGNOSTIC_SOURCE_BINDING_{window}.json',dict(target=bt,role='HISTORICAL_EVAL_ONLY',
        source_PCA_SHA=sha(folder/'SOURCE_SPACE.npz'),predictor_was_frozen_before_evaluation=True,
        target_reference_SHA=scorer.meta['stats_verified_sha256'],hidden_E12_5_read=False))
    print('DIAGNOSTICS_COMPLETE',window,len(css),len(proxy),len(decomp),flush=True)
if __name__=='__main__':
    # The single bounded numerical correction was locked while earlier jobs ran.
    # Generate it in a separate source-only process before any diagnostic target
    # is loaded here, then complete its six historical scoring cells.
    if sys.argv[1]=='H2' and (ROOT/'configs/TANGENT_PROTOCOL.json').exists() and not (ROOT/'experiments/H2/TANGENT_DEPENDENCY.npz').exists():
        import subprocess
        py='/home/share/huadjyin/home/c-zhaochenyu/miniforge3/envs/nicheflow/bin/python'
        if not (ROOT/'experiments/H2/MODULE_MEMBERSHIP_CONTROL.npz').exists():
            subprocess.run([py,'-B',str(ROOT/'src/module_membership_control.py')],check=True,cwd=ROOT)
        subprocess.run([py,'-B',str(ROOT/'src/tangent_dependency.py')],check=True,cwd=ROOT)
        subprocess.run([py,'-B',str(ROOT/'src/evaluate.py'),'H2'],check=True,cwd=ROOT)
    with lock():run(sys.argv[1])
