from common import *
import constrained_dependency as C
def model_read(path):
    a=core.arrays(path);m=json.loads(path.with_suffix('.json').read_text());meta=m.pop('blocks');m.update(a);m['blocks']=[]
    for i,b in enumerate(meta):m['blocks'].append(dict(b,**{k[len(f'b{i}_'):]:v for k,v in a.items() if k.startswith(f'b{i}_')}))
    return m
def main(window):
    U=unit(window);folder=ROOT/'experiments'/window;a=core.arrays(folder/'BASE.npz');p=a['prediction'];rows=a['rows'];labels=U['raw_labels'][rows]
    q=np.bincount(U['labels'][rows],minlength=len(U['names']));space=core.arrays(folder/'SOURCE_SPACE.npz')
    names=[]
    if (folder/'MODULE_MODEL.npz').exists():
        model=model_read(folder/'MODULE_MODEL.npz')
        for name,method in [('MARGINAL_COPULA',C.copula),('BALANCED_BLOCK',C.balance)]:
            z,t=method(p,labels,model);packet(window,name,z,rows,U,t);names.append(name)
    rr=C.moment_selection(U,q,space['scores']);m=read_model(window)
    z,t=v.emit(m,U['x'][rr],U['raw_labels'][rr],window=window)
    packet(window,'MOMENT_SELECT',z,rr,U,dict(method='90% original top-k retention + constrained source module moments',D3=t));names.append('MOMENT_SELECT')
    save(folder/'ROUND2_COMPLETE.json',dict(status='EXECUTED',window=window,candidates=names,
        rationale='Initial H2 developer scores show unconstrained selection hurts DE and block update shifts means; marginal-preserving dependency control and source-moment selection test the failure mechanism',
        target_used_for_fitting=False,not_independent_validation=True))
if __name__=='__main__':
    with lock():main(sys.argv[1])
