"""Frozen baseline accessor: no fitting, evaluator imports, or target access.

Call export(window='H2', donor=0) under core.numeric_lock(), or run this file.
"""
import os,sys,json
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
V7=Path(__file__).resolve().parents[2];sys.path.insert(0,str(V7/'src'))
import core

def historical_tri_path(window,donor):
    task={'H1':'8.5_to_9.5','H2':'9.5_to_10.5','H3':'8.5_to_10.5'}[window]
    # Frozen canonical v1 traces; no reconstruction from later target metrics.
    roots=['t1_upside_midswitch_breakthrough','t1_population_fate_expression_final','t1_p3_distribution_breakthrough',
           't1_distributional_breakthrough_v2','t1_gene_direction_breakthrough_v4',
           't1_lineage_dynamics_breakthrough_v5','t1_distributional_breakthrough_v1']
    for root in roots:
        p=core.Y/root/'predictions'/f'{window}_{task}'/f'donor{donor}'/'EMIT_TRI3_TRACE.npz'
        if p.is_file():return p
    # Exact trace filename search only; returned paths do not read any target.
    import subprocess
    cmd=['find',str(core.Y),'-maxdepth','6','-type','f','-name','EMIT_TRI3_TRACE.npz']
    result=subprocess.run(cmd,capture_output=True,text=True,timeout=90,check=True)
    for path in result.stdout.splitlines():
        p=Path(path)
        if f'{window}_{task}' in path and p.parent.name==f'donor{donor}':return p
    raise FileNotFoundError(f'Frozen TRI3 trace not found: {window}/donor{donor}')

def get(U,window='H2',donor=0):
    import numpy as np
    caps=np.bincount(U['labels'],minlength=len(U['names']))
    p=historical_tri_path(window,donor)
    with np.load(p,allow_pickle=False) as z:
        qtri=np.asarray(z['quota'],np.int64);oldrows=np.asarray(z['rows'],np.int64)
        if 'donor_ids' in z:np.testing.assert_array_equal(z['donor_ids'].astype(str),U['ids'][oldrows].astype(str))
    np.testing.assert_array_equal(np.bincount(U['labels'][oldrows],minlength=len(qtri)),qtri)
    rows=core.topk(U,qtri);np.testing.assert_array_equal(rows,oldrows)
    out=dict(names=np.asarray(U['names'],str),capacities=caps,qtri=qtri,rows_tri=rows)
    provenance={'tri':{'path':str(p),'sha256':core.sha(p),'status':'REUSED','rows_exact_match':True}}
    if window=='H2':
        ap=core.Y/'t1_gene_direction_breakthrough_v4/predictions/H2/MANIFEST_ALPHA_L1.json'
        m=json.loads(ap.read_text());qalpha=np.asarray(m['groups'][f'donor{donor}']['quota'],np.int64)
        assert all(g['quota']==qalpha.tolist() for g in m['groups'].values())
        assert (qalpha<=caps).all() and qalpha.sum()==3000
        out.update(qalpha=qalpha,rows_alpha=core.topk(U,qalpha))
        provenance['alpha']={'path':str(ap),'sha256':core.sha(ap),'status':'REUSED','valid_windows':['H2'],'all3donors_same_quota':True}
    return out,provenance

def export(window='H2',donor=0):
    U=core.unit(window,donor);out,provenance=get(U,window,donor)
    base=V7/'experiments/B_composition'/f'baselines_{window}_donor{donor}'
    core.npz_out(base.with_suffix('.npz'),**out)
    meta=dict(status='REUSED_NOT_NEW_MODEL',window=window,donor=donor,target_used=False,
              fields=list(out),filepath=str(base.with_suffix('.npz')),input_hashes=U['input_hashes'],provenance=provenance)
    core.json_out(base.with_suffix('.json'),meta);print(json.dumps(meta),flush=True)
    return meta

if __name__=='__main__':
    print('WAITING_V7_NUMERIC_LOCK baseline export',flush=True)
    with core.numeric_lock():export(sys.argv[1] if len(sys.argv)>1 else 'H2',int(sys.argv[2]) if len(sys.argv)>2 else 0)
