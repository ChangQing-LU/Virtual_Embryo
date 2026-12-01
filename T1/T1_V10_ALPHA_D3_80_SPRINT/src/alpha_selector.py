"""Deterministic quota-preserving representative selection, source fitted only."""
from common import *
from sklearn.cluster import KMeans
def stratified(U,q,embedding):
    out=[]
    for s,quota in enumerate(q):
        members=np.flatnonzero(U['labels']==s);quota=int(quota)
        if quota==0:continue
        if quota>=len(members):out.extend(members);continue
        clusters=min(16,max(2,quota//16),len(members))
        lab=KMeans(n_clusters=clusters,random_state=310,n_init=1,max_iter=60,algorithm='lloyd').fit_predict(embedding[members])
        weights=np.maximum(U['wf'][members],0);caps=np.bincount(lab,minlength=clusters)
        mass=np.bincount(lab,weights=weights,minlength=clusters)
        qc=core.allocate(mass,caps,quota)
        for c,n in enumerate(qc):
            ix=members[lab==c];out.extend(ix[np.argsort(-U['wf'][ix],kind='stable')[:n]])
    rows=core.canonical(out,U['ids']);assert len(set(rows))==len(rows)==3000
    return rows
def coverage(U,q,embedding):
    """Kernel herding toward the legitimate weighted source distribution.

    Three RBF scales approximated with fixed 48 RFF features; no target access.
    """
    out=[];rng=np.random.default_rng(391)
    for s,n in enumerate(q):
        members=np.flatnonzero(U['labels']==s);n=int(n)
        if not n:continue
        if n>=len(members):out.extend(members);continue
        a=embedding[members];a=(a-a.mean(0))/np.maximum(a.std(0),.2)
        omega=rng.normal(size=(a.shape[1],48))/np.sqrt(a.shape[1]);omega*=np.tile([.5,1,2],16)
        phi=np.cos(a@omega+rng.uniform(0,2*np.pi,48))*np.sqrt(2/48)
        weights=np.maximum(U['wf'][members],0)+1e-12;weights/=weights.sum()
        mu=weights@phi;current=np.zeros(phi.shape[1]);used=np.zeros(len(members),bool)
        for k in range(n):
            utility=phi@((k+1)*mu-current)-.5*(phi*phi).sum(1)
            utility[used]=-np.inf;j=int(utility.argmax());used[j]=True;current+=phi[j]
        out.extend(members[used])
    return core.canonical(out,U['ids'])
