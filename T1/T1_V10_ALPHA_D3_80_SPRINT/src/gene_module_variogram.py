"""Source-trained block program transport beyond the original D3 panel.

No dense gene covariance. Modules derive from training-origin PCA loadings;
each supported block gets only rank2 plus strongly bounded diagonal updates.
"""
from common import *
from sklearn.utils.extmath import randomized_svd
from scipy.spatial.distance import cdist
def feature_space(U,window):
    x=U['x'];mu=np.asarray(x.mean(0)).ravel();var=np.asarray(x.multiply(x).mean(0)).ravel()-mu*mu
    f=np.sort(np.argsort(-var,kind='stable')[:6000]);rng=np.random.default_rng(217)
    rows=np.sort(rng.choice(x.shape[0],min(1536,x.shape[0]),False));a=x[rows][:,f].toarray().astype(float)
    center=a.mean(0);scale=np.maximum(a.std(0),.2);a=(a-center)/scale
    _,_,axes=randomized_svd(a,n_components=16,n_iter=2,random_state=217)
    scores=np.empty((x.shape[0],16),np.float32)
    for lo in range(0,len(scores),256):scores[lo:lo+256]=((x[lo:lo+256][:,f].toarray()-center)/scale)@axes.T
    return dict(features=f,center=center,scale=scale,axes=axes,scores=scores,feature_policy='Top6000 origin-only variance; randomized source PCA16')
def fit(U,window,space,d3features,shuffle_membership=False):
    origin=core.WINDOWS[window]['origin'];past={8.5:None,9.5:8.5,10.5:9.5}[origin]
    fs=space['features'];outside=~np.isin(fs,d3features);f=fs[outside]
    assignments=np.abs(space['axes'][:8,outside]).argmax(0)
    if shuffle_membership:
        # Refit each gene's statistics after a fixed membership permutation.
        assignments=np.random.default_rng(882).permutation(assignments)
    if past is None:return dict(status='IDENTITY_NO_LEGAL_PAST',blocks=[],features=f,assignments=assignments)
    xp,lp,_,binding=core.official(past);lp=np.asarray(lp,str);raw=np.asarray(U['raw_labels'],str)
    groups=sorted({core.parent_of(s) for s in raw});blocks=[];rng=np.random.default_rng(481)
    op=np.array([core.parent_of(s) for s in raw]);pp=np.array([core.parent_of(s) for s in lp])
    for group in groups:
        ro=np.flatnonzero(op==group);rp=np.flatnonzero(pp==group)
        if min(len(ro),len(rp))<64:continue
        ro=np.sort(rng.choice(ro,min(192,len(ro)),False));rp=np.sort(rng.choice(rp,min(192,len(rp)),False))
        a=U['x'][ro][:,f].toarray().astype(float);b=xp[rp][:,f].toarray().astype(float)
        for module in range(8):
            ix=np.flatnonzero(assignments==module)
            if len(ix)<16:continue
            aa=a[:,ix];bb=b[:,ix];va=aa.var(0)+.025;vb=bb.var(0)+.025
            # Both measured halves must agree in direction. Technical stability only.
            da=np.log((aa[::2].var(0)+.025)/(bb[::2].var(0)+.025))
            db=np.log((aa[1::2].var(0)+.025)/(bb[1::2].var(0)+.025))
            valid=(da*db>0)&((aa>0).mean(0)>=.05)&((bb>0).mean(0)>=.05)
            if valid.sum()<12:continue
            ix=ix[valid];aa=a[:,ix];bb=b[:,ix];mu=aa.mean(0);sd=np.maximum(aa.std(0),.2)
            zz=(aa-mu)/sd
            _,_,basis=randomized_svd(zz,n_components=2,n_iter=2,random_state=21)
            za=zz@basis.T;zb=(bb-bb.mean(0))/sd@basis.T
            co=.9*np.cov(za,rowvar=False)+.1*np.eye(2);cp=.9*np.cov(zb,rowvar=False)+.1*np.eye(2)
            root=v.T._power(co,.5);inv=v.T._power(co,-.5);e,ev=np.linalg.eigh(v.T._spd(inv@cp@inv))
            forward=np.exp(np.clip(-.25*np.log(e),np.log(.85),np.log(1.18)))
            ct=v.T._spd(root@((ev*forward)@ev.T)@root)
            transport=inv@v.T._power(root@ct@root,.5)@inv
            ratio=np.exp(np.clip(.125*np.log((aa.var(0)+.025)/(bb.var(0)+.025)),np.log(.9),np.log(1.11)))
            mean_gain=np.clip((aa.mean(0)+.05)/(bb.mean(0)+.05),.9,1.11)**.125
            blocks.append(dict(parent=group,module=module,features=f[ix],mu=mu,sd=sd,basis=basis,
                transport=transport,ratio=ratio,mean_gain=mean_gain,n_origin=len(ro),n_past=len(rp),
                technical_sign_stability=float(valid.mean()),independent_biological_samples='UNKNOWN'))
    return dict(status='FIT_SOURCE_ONLY',blocks=blocks,features=f,assignments=assignments,past=binding,
        shuffled_membership=bool(shuffle_membership),
        warning='Technical half agreement is not biological replication; fixed update strengths, no target tuning')
def apply(p,labels,model,variant='BLOCK_COV'):
    out=p.copy();raw=p[:,model['features']].copy();f=model['features'];parents=np.array([core.parent_of(s) for s in labels]);rng=np.random.default_rng(752)
    groups=sorted(set(parents));shuffle={a:b for a,b in zip(groups,np.roll(groups,1))}
    for block in model['blocks']:
        parent=shuffle[block['parent']] if variant=='SHUFFLED_STATE' else block['parent']
        rr=np.flatnonzero(parents==parent)
        if not len(rr):continue
        ff=block['features'];mu=block['mu'];sd=block['sd'];basis=block['basis']
        if variant=='SHUFFLED_MODULE':
            perm=rng.permutation(len(ff));ff=ff[perm]
        a=p[np.ix_(rr,ff)].astype(float);positive=a>0;z=(a-mu)/sd
        if variant=='ABUNDANCE_ONLY':proposed=a*block['mean_gain']
        else:
            if variant!='MODULE_VAR':z+=((z@basis.T)@(block['transport'].T-np.eye(2)))@basis
            proposed=mu+z*sd*block['ratio']
        out[np.ix_(rr,ff)]=np.where(positive,np.maximum(proposed,1e-7),0).astype('f4')
    # Only the extra panel changes, with its own exact linear mass. D3 panel untouched.
    for lo in range(0,len(p),128):
        old=np.expm1(raw[lo:lo+128].astype(float));new=np.expm1(out[lo:lo+128,f].astype(float))
        gains=np.divide(old.sum(1),new.sum(1),out=np.ones(len(new)),where=new.sum(1)>0)
        out[lo:lo+128,f]=np.log1p(new*gains[:,None]).astype('f4')
    assert np.array_equal(p==0,out==0)
    return out,dict(variant=variant,blocks=len(model['blocks']),extra_panel_genes=len(f),
        changed_genes=int(np.any(p!=out,axis=0).sum()),pseudobulk_shift_L2=float(np.linalg.norm(out.mean(0)-p.mean(0))),
        baseline_D3_panel_unchanged=True,zero_support_preserved=True)
