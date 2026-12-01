"""Source-only V7 interface. Evaluator/target caches are absent from this module."""
import os,sys,csv,json,hashlib,resource,shutil,fcntl,contextlib,functools,datetime,ast
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
resource.setrlimit(resource.RLIMIT_AS,(24*1024**3,24*1024**3))
import numpy as np
ROOT=Path(__file__).resolve().parents[1];Y=ROOT.parent;OLD=Y/'t1_round1'
if str(OLD) not in sys.path:sys.path.insert(0,str(OLD))
WINDOWS={'H1':dict(origin=8.5,target=9.5),'H2':dict(origin=9.5,target=10.5),'H3':dict(origin=8.5,target=10.5),'H4':dict(origin=10.5,target=12.5)}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def arrays(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def guard(extra=0):
 if shutil.disk_usage(ROOT).free-extra<10*1024**3:raise RuntimeError('10GiB disk floor')
 if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>42*1024**3:raise RuntimeError('42GiB RSS guard')
def clean(x):
 if isinstance(x,Path):return str(x)
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [clean(v) for v in x]
 return x
def json_out(p,x):
 p=Path(p);assert p.resolve().is_relative_to(ROOT);p.parent.mkdir(parents=True,exist_ok=True);guard()
 with p.open('x') as f:json.dump(clean(x),f,indent=2,ensure_ascii=False)
def table(p,rr):
 assert rr;p=Path(p);assert p.resolve().is_relative_to(ROOT);p.parent.mkdir(parents=True,exist_ok=True);guard()
 with p.open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rr for k in r)));w.writeheader();w.writerows(clean(rr))
def npz_out(p,**kw):
 p=Path(p);assert p.resolve().is_relative_to(ROOT);p.parent.mkdir(parents=True,exist_ok=True);guard(sum(getattr(v,'nbytes',0) for v in kw.values()))
 with p.open('xb') as f:np.savez_compressed(f,**kw)
@contextlib.contextmanager
def numeric_lock():
 with (ROOT/'logs/numeric.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  try:guard();yield
  finally:fcntl.flock(f,fcntl.LOCK_UN)
@functools.lru_cache(maxsize=2)
def official(stage):
 if float(stage) not in (8.5,9.5,10.5):raise PermissionError('Only admitted official early stages; never E12.5')
 from t1v5.data.p3_distal_statistics import load_official
 return load_official(f'E{float(stage):.1f}')
def panel():
 from t1exec.contracts import panel as p
 return np.asarray(p(),str)
def assert_cutoff(stage,window):
 if float(stage)>WINDOWS[window]['origin']:raise PermissionError('Future official input in predictor')
@functools.lru_cache(maxsize=2)
def unit(window,donor=0):
 spec=WINDOWS[window];origin=spec['origin'];target=spec['target']
 if window=='H4':raise ValueError('Use H4 input diagnostic only; historical replay interface intentionally H1-H3')
 p=Y/'t1_preselection_fusion_calibration_breakthrough/evidence/c1_replay'/f'{window}_donor{donor}.npz';rep=arrays(p)
 assert float(rep['origin'])==origin and float(rep['target'])==target
 fit=OLD/'t1v5/runs/p3_score_breakthrough'/f'fit_{origin:g}_to_{target:g}_v2'
 from t1v5.training.p3_distal_sprint import load_fit
 previous=Path.cwd()
 try:
  os.chdir(OLD);meta,model,_,_=load_fit(fit,donor)
 finally:os.chdir(previous)
 assert meta['cutoff']==origin
 x,raw,ids,binding=official(origin);names=[str(n) for n in model['names']];lookup={n:i for i,n in enumerate(names)}
 labels=np.array([lookup[str(v)] for v in raw],np.int32);np.testing.assert_array_equal(labels,rep['labels']);assert binding['sha256']==str(rep['origin_sha256'])
 return dict(x=x,labels=labels,raw_labels=raw,ids=ids,names=names,quotas=rep['quotas'].astype(np.int64),rows_F=rep['rows_F'].astype(np.int64),wf=rep['weights_F'].astype(float),scores=rep['scores'].astype(float),pooled_target=rep['pooled_target'].astype(float),rep=rep,binding=binding,model=model,fit_meta=meta,input_hashes={str(p):sha(p),str(fit/'FIT.json'):sha(fit/'FIT.json')})
def canonical(rows,ids):
 rows=np.asarray(rows,np.int64);return rows[np.argsort(np.asarray(ids)[rows],kind='stable')]
def allocate(mass,caps,total=3000):
 mass=np.maximum(np.asarray(mass,float),0);caps=np.asarray(caps,np.int64);assert caps.sum()>=total
 q=np.zeros(len(caps));free=caps>0;left=float(total)
 while free.any() and left>1e-9:
  m=mass[free];m=m if m.sum()>0 else np.ones(len(m));proposal=left*m/m.sum();idx=np.flatnonzero(free);sat=proposal>=caps[idx]
  if not sat.any():q[idx]=proposal;break
  q[idx[sat]]=caps[idx[sat]];left-=caps[idx[sat]].sum();free[idx[sat]]=False
 ans=np.floor(q).astype(np.int64);need=total-int(ans.sum());eligible=np.flatnonzero(ans<caps);order=eligible[np.argsort(-(q[eligible]-ans[eligible]),kind='stable')];ans[order[:need]]+=1
 assert ans.sum()==total and np.all(ans<=caps);return ans
def topk(U,quotas=None,key=None):
 q=U['quotas'] if quotas is None else np.asarray(quotas,np.int64);key=U['wf'] if key is None else np.asarray(key);out=[]
 for s,n in enumerate(q):
  members=np.flatnonzero(U['labels']==s);assert n<=len(members)
  out.extend(members[np.argsort(-key[members],kind='stable')[:n]])
 out=canonical(out,U['ids']);assert len(out)==len(set(out))==int(q.sum());return out
def normalize_log(x):
 z=np.maximum(np.asarray(x,float),0);linear=np.expm1(z);depth=linear.sum(1);assert (depth>0).all();linear*=10000/depth[:,None];return np.log1p(linear).astype('f4')
def integrity(p,ids=None):
 p=np.asarray(p);assert 1000<=len(p)<=5118 and p.shape[1]==32285 and p.dtype==np.float32 and np.isfinite(p).all() and (p>=0).all()
 err=0.
 for i in range(0,len(p),128):err=max(err,float(np.abs(np.expm1(p[i:i+128].astype(float)).sum(1)-10000).max()))
 assert err<=21.;return dict(cells=len(p),genes=p.shape[1],dtype=str(p.dtype),finite_nonnegative=True,CP10K_max_abs_error=err,unique_donors=len(set(ids)) if ids is not None else None)
# Narrow, exact extraction of the already-audited ontology and allocator helpers.
_cp=Y/'t1_gene_direction_breakthrough_v4/src/composition.py';_tree=ast.parse(_cp.read_text());_nodes=[]
for _n in _tree.body:
 if isinstance(_n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('PARENT','PARENT_ORDER','UNKNOWN') for t in _n.targets):_nodes.append(_n)
 if isinstance(_n,ast.FunctionDef) and _n.name=='parent_of':_nodes.append(_n)
exec(compile(ast.Module(body=_nodes,type_ignores=[]),str(_cp),'exec'),globals())
