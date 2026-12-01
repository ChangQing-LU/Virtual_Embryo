"""Bounded pre-registered generation. This module never imports evaluation."""
from common import *
import argparse,gc
from alpha_selector import stratified,coverage
from alpha_composition import hierarchical
import gene_module_variogram as M
NAMES=['BASE','HIERARCHICAL','SUPPORT_AWARE','STRATIFIED','COVERAGE','MODULE_SELECT',
       'MODULE_VAR','BLOCK_COV','SHUFFLED_MODULE','SHUFFLED_STATE','ABUNDANCE_ONLY','NO_D3_COV']
def freeze_model(path,m):
    arrays={};meta={}
    for k,x in m.items():
        if k=='blocks':continue
        if isinstance(x,np.ndarray):arrays[k]=x
        else:meta[k]=x
    meta['blocks']=[]
    for i,b in enumerate(m.get('blocks',[])):
        record={}
        for k,x in b.items():
            if isinstance(x,np.ndarray):arrays[f'b{i}_{k}']=x
            else:record[k]=x
        meta['blocks'].append(record)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:np.savez_compressed(f,**arrays)
    save(path.with_suffix('.json'),meta)
def run(window):
    out=ROOT/'experiments'/window
    U=unit(window);rows=core.canonical(U['baseline_rows'],U['ids'])
    q=np.bincount(U['labels'][rows],minlength=len(U['names']));U['quotas']=q
    m=read_model(window);raw=U['x'][rows];labels=U['raw_labels'][rows]
    base,tr=v.emit(m,raw,labels,window=window)
    if window=='H2':
        original=core.arrays(V8/'predictions/H2/ALPHA_D3.npz')
        np.testing.assert_array_equal(base,original['prediction'])
    if not (out/'BASE.npz').exists():packet(window,'BASE',base,rows,U,dict(D3=tr,frozen_reuse='V8 ALPHA_D3 exact' if window=='H2' else 'Applicable window TOPK+D3 source-only'))
    print('FITTING_SOURCE_SPACE',window,flush=True);space=M.feature_space(U,window)
    spath=out/'SOURCE_SPACE.npz'
    if not spath.exists():
        with spath.open('xb') as f:np.savez_compressed(f,**{k:v for k,v in space.items() if isinstance(v,np.ndarray)})
    srcspace=space['scores'][:,:12]
    # Module-aware selection adds source-trained global program summaries, not target markers.
    module_scores=np.empty((len(U['ids']),8),np.float32);f=space['features'];assign=np.abs(space['axes'][:8]).argmax(0)
    for lo in range(0,len(module_scores),256):
        a=U['x'][lo:lo+256][:,f].toarray();a=(a-space['center'])/space['scale']
        for j in range(8):module_scores[lo:lo+256,j]=a[:,assign==j].mean(1) if np.any(assign==j) else 0
    module_scores/=np.maximum(module_scores.std(0),.2)
    selectors={'STRATIFIED':lambda:stratified(U,q,srcspace),'COVERAGE':lambda:coverage(U,q,srcspace),
        'MODULE_SELECT':lambda:stratified(U,q,np.c_[srcspace[:,:8],module_scores])}
    for name,selector in selectors.items():
        if (out/(name+'.npz')).exists():continue
        print('SELECT',window,name,flush=True);rr=selector();labs=U['raw_labels'][rr]
        p,t=v.emit(m,U['x'][rr],labs,window=window)
        packet(window,name,p,rr,U,dict(selector=name,D3=t,fixed_quota=True,source_space_SHA=sha(spath)))
        del p;gc.collect()
    if window=='H2':
        for name,support in [('HIERARCHICAL',False),('SUPPORT_AWARE',True)]:
            if (out/(name+'.npz')).exists():continue
            qq,t=hierarchical(U,q,window,support_only=support);rr=core.topk(U,qq)
            p,dt=v.emit(m,U['x'][rr],U['raw_labels'][rr],window=window)
            packet(window,name,p,rr,U,dict(composition=t,quotas=qq,D3=dt,parent_quota_preserved=True))
            del p
        model=M.fit(U,window,space,m['features']);freeze_model(out/'MODULE_MODEL.npz',model)
        table(ROOT/'evidence'/f'MODULE_SUPPORT_{window}.csv',[dict(parent=b['parent'],module=b['module'],genes=len(b['features']),
            n_origin=b['n_origin'],n_past=b['n_past'],technical_sign_stability=b['technical_sign_stability'],
            biological_independent_samples='UNKNOWN',past_stage=8.5,origin_stage=9.5) for b in model['blocks']])
        for name in ['MODULE_VAR','BLOCK_COV','SHUFFLED_MODULE','SHUFFLED_STATE','ABUNDANCE_ONLY']:
            if (out/(name+'.npz')).exists():continue
            p,t=M.apply(base,labels,model,name);packet(window,name,p,rows,U,t);del p
        if not (out/'NO_D3_COV.npz').exists():
            p,t=v.emit(m,raw,labels,variant='NO_COV',window=window);packet(window,'NO_D3_COV',p,rows,U,t)
    save(out/'GENERATION_COMPLETE.json',dict(window=window,status='EXECUTED',all_predictor_inputs_cutoff=core.WINDOWS[window]['origin'],
        scorer_imported=False,target_read=False,candidates=[p.stem for p in out.glob('*.npz') if p.stem not in ('SOURCE_SPACE','MODULE_MODEL')],
        limitations='H1/H3 have no earlier official stage; D3/modules not treated as dynamic transfer successes. Source labels lack verified independent donor IDs.'))
    core.unit.cache_clear();core.official.cache_clear();gc.collect()
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('window',choices=['H1','H2','H3']);args=a.parse_args()
    with lock():run(args.window)
