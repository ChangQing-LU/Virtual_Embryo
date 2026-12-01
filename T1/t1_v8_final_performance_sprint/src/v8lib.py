"""V8 isolated writes, frozen V7 numerical definitions and historical evaluator."""
import os,sys,json,hashlib,copy,datetime,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import core
import numpy as np
from scipy import sparse
R=core.ROOT;V7=R.parent/'t1_v7_full_forward_breakthrough'
sys.path.append(str(V7/'src'))
import d3_transport as T
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def load_h2():
 p=V7/'experiments/D_distribution/H2_FULL_SOURCE_FIT.npz';j=p.with_suffix('.json');a=core.arrays(p);v=json.loads(j.read_text());m={k:x for k,x in v.items() if k!='groups'}
 m.update({k:a[k] for k in ('features','basis','center','scale','training_rows')});m['groups']={}
 for key,meta in v['groups'].items():
  pre=f'g{meta["index"]}_';g=dict(meta);g.update({k[len(pre):]:x for k,x in a.items() if k.startswith(pre)});g['drift']=np.zeros_like(g['drift']);m['groups'][key]=g
 m['v8_input_SHA']={str(p):core.sha(p),str(j):core.sha(j)};return m
def freeze_model(m,name):
 out=R/'models'/name
 if out.with_suffix('.npz').exists():return
 a={k:m[k] for k in ('features','basis','center','scale','training_rows')};v={k:x for k,x in m.items() if k not in a and k!='groups'};v['groups']={}
 for i,(key,g) in enumerate(m['groups'].items()):
  v['groups'][key]=dict(index=i,**{k:x for k,x in g.items() if not isinstance(x,np.ndarray) and k!='index'})
  a.update({f'g{i}_{k}':x for k,x in g.items() if isinstance(x,np.ndarray)})
 core.npz_out(out.with_suffix('.npz'),**a);core.json_out(out.with_suffix('.json'),v)
def fresh(window):
 m=T.fit(window)
 for g in m['groups'].values():g['drift']=np.zeros_like(g['drift'])
 freeze_model(m,window+'_D3');return m
def emit(m,x,labels,variant='D3',window=None):
 window=window or m['window'];v=m
 if variant=='NO_COV':
  v=copy.deepcopy(m)
  for g in v['groups'].values():g['transport']=np.eye(8)
 p,tr=T.generate(window,dict(x=x,labels=labels),seed=0,variant='D2',model=v)
 tr.update(v8_variant=variant,zero_drift=True,output_mean_not_guaranteed_fixed=True)
 return p,tr
def packet(window,name,p,rows,ids,trace,donor=0):
 path=R/'predictions'/window/(name+'.npz')
 if path.exists():
  assert path.with_suffix('.seal.json').exists();return path
 order=np.argsort(np.asarray(ids).astype(str),kind='stable');rows=np.asarray(rows)[order];ids=np.asarray(ids).astype(str)[order];p=np.asarray(p,dtype='f4')[order]
 iv=core.integrity(p,ids);assert len(set(ids))==len(ids)
 core.npz_out(path,prediction=p,rows=rows,ids=ids)
 core.json_out(path.with_suffix('.seal.json'),dict(status='SEALED',evidence_class='DEV' if window!='H4' else 'EXPLORATORY',window=window,candidate=name,cutoff=core.WINDOWS[window]['origin'],donor_seed=donor,packet_SHA=core.sha(path),prediction_SHA=digest(p),ids_SHA=digest(ids),integrity=iv,trace=trace,code_SHA={str(f):core.sha(f) for f in (Path(__file__),R/'src/core.py',R/'src/d3_transport.py')},target_used=False,sealed_UTC=now()))
 print('SEALED',window,name,iv,flush=True);return path
def score(path,window,alias=None,donor=0):
 path=Path(path);seal=json.loads(path.with_suffix('.seal.json').read_text());assert core.sha(path)==seal['packet_SHA'];name=path.stem;out=R/'evidence/receipts'/window/name;out.mkdir(parents=True,exist_ok=True)
 expected=[out/f'{sp}_eval{s}.json' for sp in ('S1','S2') for s in (0,1,2)]
 if all(p.exists() for p in expected):return
 with np.load(path,allow_pickle=False) as z:p=z['prediction'];ids=z['ids']
 assert digest(p)==seal['prediction_SHA']
 # Reuse only exact matrix SHA, same frozen scorer, split and technical seed.
 reused={}
 for op in sorted((R/'evidence/receipts'/window).glob('*/*_eval*.json')):
  z=json.loads(op.read_text())
  if z['prediction_SHA']==seal['prediction_SHA'] and z['score_protocol']=='legacy' and z['evaluator_SHA']==core.sha(V7/'src/evaluation/__init__.py'):reused[(z['split'],z['eval_seed'])]=(z,str(op))
 if alias:
  old=V7/'evidence/suite_v1'/window/alias
  for sp in ('S1','S2'):
   for s in (0,1,2):
    op=old/f'{sp}_eval{s}.json'
    if op.exists():
     z=json.loads(op.read_text())
     if z['prediction_SHA']==seal['prediction_SHA'] and z['score_protocol']=='legacy' and z['evaluator_SHA']==core.sha(V7/'src/evaluation/__init__.py'):reused[(sp,s)]=(z,str(op))
 with core.numeric_lock():
  from evaluation import load
  for sp in ('S1','S2'):
   todo=[s for s in (0,1,2) if not (out/f'{sp}_eval{s}.json').exists()]
   need=any((sp,s) not in reused for s in todo);sc=load(window,sp) if need else None;pc=sc.project(p) if need else None
   for s in todo:
    if (sp,s) in reused:
     old,op=reused[(sp,s)];v=dict(old);v.update(status='REUSED',reused_receipt=op)
    else:
     o=sc.score(p,pc,s);v=dict(status='EXECUTED',DES=o['raw']['DES'],DCS=o['raw']['DCS'],MMD2=o['raw']['MMD'],CSS=o['raw']['CSS'],MMD_components=o['MMD_components'],up_hits=o['up_hits'],down_hits=o['down_hits'],gene_pair_count=o['gene_pair_count'],target_reference_ID=sc.meta['stats_verified_sha256'],evaluator_SHA=core.sha(V7/'src/evaluation/__init__.py'))
    v.update(candidate=name,window=window,donor_seed=donor,split=sp,eval_seed=s,prediction_SHA=seal['prediction_SHA'],packet_SHA=core.sha(path),score_protocol='legacy',N=len(p),evidence_class='DEV',biological_independent_units='UNKNOWN_NOT_EMISSION_SEEDS',timestamp=now())
    core.json_out(out/f'{sp}_eval{s}.json',v);print('SCORE',window,name,sp,s,{k:v[k] for k in ('DES','DCS','MMD2','CSS','status')},flush=True)
def h5ad(path,window,name=None):
 import anndata as ad
 import pandas as pd
 path=Path(path);s=json.loads(path.with_suffix('.seal.json').read_text());a=core.arrays(path);p=a['prediction'];ids=a['ids'];rows=a['rows'];dest=path.parent/((name or path.stem)+'.h5ad')
 if dest.exists():return dest
 core.guard(p.nbytes);obs=pd.DataFrame(dict(source_row=rows,source_donor_id=ids,expression_status='SOURCE_DERIVED',evidence_class=s['evidence_class']),index=ids)
 data=ad.AnnData(sparse.csr_matrix(p),obs=obs,var=pd.DataFrame(index=core.panel()));data.uns['V8']=dict(window=window,packet_SHA=core.sha(path),matrix_SHA=s['prediction_SHA'],official_calls=0)
 data.write_h5ad(dest,compression='gzip');v=ad.read_h5ad(dest);back=v.X.toarray();assert digest(back)==s['prediction_SHA'];np.testing.assert_array_equal(v.var_names.to_numpy(str),core.panel());core.integrity(back,ids)
 core.json_out(dest.with_suffix('.h5ad.json'),dict(status='EXECUTED_ROUNDTRIP_PASS',path=str(dest),SHA256=core.sha(dest),matrix_SHA=s['prediction_SHA'],integrity=s['integrity'],evidence_class=s['evidence_class'],source_packet_SHA=core.sha(path),target_read=False,official_calls=0))
 print('H5AD_PASS',str(dest),flush=True);return dest
