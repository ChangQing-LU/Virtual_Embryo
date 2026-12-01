"""V13 isolated outputs; inherited exact source loader/D3, no target imports."""
import os,sys,json,csv,hashlib,datetime,fcntl,contextlib,shutil,importlib.util
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
import numpy as np
from scipy import sparse
ROOT=Path(__file__).resolve().parents[1]
Y=Path('/home/share/huadjyin/home/c-zhaochenyu/yulu')
V10=Y/'T1_V10_ALPHA_D3_80_SPRINT'
spec=importlib.util.spec_from_file_location('_v13_frozen_v10',V10/'src/common.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
core=old.core;v=old.v;V7=old.V7;V8=old.V8
CHAMP=V10/'champion/ALPHA_L1_D3_H4_EXPLORATORY.h5ad'
CHAMP_SHA='687aeca099a9add3f1b4d0c24aabbc2689e2cc1e9678e6079c70121601205287'
MATRIX_SHA='ccf0c4721c43c85e9149184330e01049bdd3871945d1b6ef0066a521d7e1b3b4'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):return core.sha(p)
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def clean(a):
    if isinstance(a,dict):return {str(k):clean(x) for k,x in a.items()}
    if isinstance(a,(tuple,list)):return [clean(x) for x in a]
    if isinstance(a,np.ndarray):return clean(a.tolist())
    if isinstance(a,np.generic):return clean(a.item())
    if isinstance(a,Path):return str(a)
    if isinstance(a,float) and not np.isfinite(a):return None
    return a
def guard(pending=0):assert shutil.disk_usage(ROOT).free-int(pending)>3*1024**3,'V13 3GiB physical-volume reserve including pending write'
def save(p,a):
    p=Path(p);assert p.resolve().is_relative_to(ROOT);guard();p.parent.mkdir(parents=True,exist_ok=True)
    assert not p.exists(),f'Immutable output already exists: {p}'
    temp=p.with_name(p.name+f'.writing-{os.getpid()}')
    with temp.open('x') as f:json.dump(clean(a),f,ensure_ascii=False,indent=2,allow_nan=False)
    os.link(temp,p);temp.unlink();guard()
def table(p,rr):
    if not rr:return
    p=Path(p);guard();p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rr for k in r)));w.writeheader();w.writerows(clean(rr))
def npz(p,**a):
    p=Path(p);guard(sum(getattr(v,'nbytes',0) for v in a.values())*1.1+(1<<20));p.parent.mkdir(parents=True,exist_ok=True)
    assert not p.exists(),f'Immutable output already exists: {p}'
    temp=p.with_name(p.name+f'.writing-{os.getpid()}')
    with temp.open('xb') as f:np.savez_compressed(f,**a)
    os.link(temp,p);temp.unlink();guard()
def load(p):return core.arrays(p)
def freeze_tree(p,model):
    arrays={}
    def visit(z):
        if isinstance(z,np.ndarray):
            k='a'+str(len(arrays));arrays[k]=z;return {'__array__':k}
        if isinstance(z,dict):return {str(k):visit(a) for k,a in z.items()}
        if isinstance(z,(list,tuple)):return [visit(a) for a in z]
        return clean(z)
    tree=visit(model);npz(p,**arrays);save(Path(p).with_suffix('.json'),tree)
def thaw_tree(p):
    a=load(p);tree=json.loads(Path(p).with_suffix('.json').read_text())
    def visit(z):
        if isinstance(z,dict):
            if set(z)=={'__array__'}:return a[z['__array__']]
            return {k:visit(x) for k,x in z.items()}
        if isinstance(z,list):return [visit(x) for x in z]
        return z
    return visit(tree)
@contextlib.contextmanager
def lock():
    with (ROOT/'logs/numeric.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);guard()
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)
def command():
    with (ROOT/'manifests/COMMANDS.jsonl').open('a') as f:
        f.write(json.dumps(dict(UTC=now(),argv=sys.argv,cwd=str(Path.cwd()),python=sys.executable))+'\n')

