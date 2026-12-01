"""V10 source-only interfaces. Historical truth is imported only by evaluate.py."""
import os,sys,json,csv,hashlib,fcntl,contextlib,shutil,datetime
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
Y=Path('/home/share/huadjyin/home/c-zhaochenyu/yulu')
V8=Y/'t1_v8_final_performance_sprint';V7=Y/'t1_v7_full_forward_breakthrough'
sys.path.insert(0,str(V8/'src'))
import v8lib as v
core=v.core
import numpy as np
from scipy import sparse
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def guard():
    assert shutil.disk_usage(ROOT).free>10*1024**3,'10GiB physical output-volume reserve'
def sha(p):return core.sha(p)
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def save(p,z):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);guard()
    with p.open('x') as f:json.dump(core.clean(z),f,indent=2,ensure_ascii=False,allow_nan=False)
def table(p,rr):
    if not rr:return
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);guard()
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rr for k in r)));w.writeheader();w.writerows(core.clean(rr))
@contextlib.contextmanager
def lock():
    with (ROOT/'logs/numeric.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);guard();yield
def read_model(window):
    if window=='H2':return v.load_h2()
    p=V8/'models'/f'{window}_D3.npz'
    if not p.exists():
        m=v.T.fit(window)
        for g in m['groups'].values():g['drift']=np.zeros_like(g['drift'])
        return m
    a=core.arrays(p);meta=json.loads(p.with_suffix('.json').read_text())
    m={k:x for k,x in meta.items() if k!='groups'}
    m.update({k:a[k] for k in ('features','basis','center','scale','training_rows')});m['groups']={}
    for key,g in meta['groups'].items():
        pre=f'g{g["index"]}_';m['groups'][key]=dict(g,**{k[len(pre):]:value for k,value in a.items() if k.startswith(pre)})
        assert np.all(m['groups'][key]['drift']==0)
    return m
def unit(window):
    if window!='H4':
        U=core.unit(window);sel=V7/'experiments/selections'/window/('ALPHA_L1.npz' if window=='H2' else 'TOPK_W.npz')
        U['baseline_rows']=core.arrays(sel)['rows'];return U
    x,raw,ids,b=core.official(10.5)
    rep=core.arrays(Y/'t1_round1/t1v5/runs/p3_score_breakthrough/snapshot_10_5_v2/representation.npz')
    lin=core.arrays(ROOT/'champion/SOURCE_LINEAGE.npz')
    binding=json.loads((V8/'manifests/H4_ASSET_BINDING.json').read_text())
    wp=Path(binding['old_B1_H4']['source_row_inputs']['wf'].split('::')[0])
    np.testing.assert_array_equal(rep['cell_ids'].astype(str),ids)
    return dict(x=x,raw_labels=np.asarray(raw,str),labels=rep['labels'],ids=np.asarray(ids,str),names=rep['names'].astype(str).tolist(),
        wf=core.arrays(wp)['solver_weights'],scores=rep['scores'],binding=b,baseline_rows=lin['rows'],
        quotas=lin['quotas'],input_hashes={str(wp):sha(wp)})
def packet(window,name,p,rows,U,trace):
    dest=ROOT/'experiments'/window/(name+'.npz');dest.parent.mkdir(parents=True,exist_ok=True)
    rows=np.asarray(rows);order=np.argsort(np.asarray(U['ids'])[rows],kind='stable')
    rows=rows[order];p=np.asarray(p)[order];ids=U['ids'][rows]
    iv=core.integrity(p,ids)
    with dest.open('xb') as f:np.savez_compressed(f,prediction=p,rows=rows,ids=ids)
    save(dest.with_suffix('.json'),dict(candidate=name,window=window,origin=core.WINDOWS[window]['origin'],
        prediction_SHA=digest(p),packet_SHA=sha(dest),source=U['binding'],integrity=iv,trace=trace,
        target_used_for_generation=False,source_id_order='stable canonical',evidence_class='EXPLORATORY' if window=='H4' else 'DEV',created=now()))
    print('GENERATED',window,name,iv,flush=True)
    return dest
