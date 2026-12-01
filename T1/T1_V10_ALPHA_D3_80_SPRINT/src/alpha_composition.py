"""Fine-state updates preserve every frozen parent quota; no alpha rescan."""
from common import *
def hierarchical(U,q,window,support_only=False):
    origin=core.WINDOWS[window]['origin'];past={8.5:None,9.5:8.5,10.5:9.5}[origin]
    if past is None:return np.array(q),dict(status='IDENTITY_NO_LEGAL_PAST')
    _,lp,_,binding=core.official(past);names=U['names'];raw=U['raw_labels'];caps=np.bincount(U['labels'],minlength=len(names))
    horizon=core.WINDOWS[window]['target']-origin;out=np.array(q).copy();audit=[]
    for p in core.PARENT_ORDER:
        ix=np.array([i for i,s in enumerate(names) if core.parent_of(s)==p],int)
        if not len(ix):continue
        old=np.array([(lp==names[i]).sum() for i in ix],float);curr=caps[ix].astype(float)
        n=int(out[ix].sum())
        if not n:continue
        # Missing label or changed annotation is not treated as a measured zero.
        valid=(old>=24)&(curr>=48);gain=np.ones(len(ix))
        if valid.sum()>=2:
            prev=(old+8)/(old.sum()+8*len(ix));now=(curr+8)/(curr.sum()+8*len(ix))
            if support_only:
                fraction=np.divide(q[ix],curr,out=np.zeros(len(ix)),where=curr>0)
                relative=fraction/np.maximum(np.median(fraction[fraction>0]),1e-9)
                gain[valid]=1/np.sqrt(np.maximum(relative[valid],1))
            else:
                change=np.log(now/prev);change-=np.average(change,weights=curr)
                confidence=np.minimum(old,curr)/(np.minimum(old,curr)+64)
                gain[valid]=np.exp(np.clip(.5*horizon*confidence[valid]*change[valid],np.log(2/3),np.log(1.5)))
        out[ix]=core.allocate(q[ix]*gain,caps[ix],n)
        for i,g,ok in zip(ix,gain,valid):audit.append(dict(parent=p,state=names[i],multiplier=float(g),label_pair_supported=bool(ok)))
    assert out.sum()==sum(q)==3000 and np.all(out<=caps)
    return out,dict(status='FIT_SOURCE_ONLY',past=binding,rule='support-aware capacity' if support_only else 'half-strength smoothed conditional log-share trend',states=audit,parent_totals_preserved=True)
