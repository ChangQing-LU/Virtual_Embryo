"""Source-only fixed realization. This module never imports evaluation."""
import sys,json,argparse,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import core
import numpy as np
from evaluate_suite import save_rows
R=core.ROOT
def tilt(U,delta):
 d=np.asarray(delta,float);assert d.shape==(32285,) and np.isfinite(d).all()
 norm=np.linalg.norm(d);align=np.asarray(U['x'] @ (d/max(norm,1e-30))).ravel();z=np.zeros(len(align))
 for s in range(len(U['names'])):
  ix=U['labels']==s;v=align[ix];sd=np.std(v);z[ix]=(v-v.mean())/sd if sd>1e-12 else 0.
 key=U['wf']*np.exp(.15*np.clip(z,-8,8));return core.topk(U,key=key),dict(delta_norm=float(norm),strength=.15,alignment='source expression dot forecast delta; standardized within fine state',alignment_clip=8)
def prepare(window):
 paths=[]
 with core.numeric_lock():
  U=core.unit(window)
  for name,rows in [('FROZEN_FULL',U['rows_F']),('TOPK_W',core.topk(U))]:paths.append(str(save_rows(U,window,name,rows,dict(status='REUSED_SOURCE_MECHANISM'))))
  if window=='H2':
   f=R/'experiments/B_composition/baselines_H2_donor0.npz'
   if f.exists():
    b=core.arrays(f)
    for name,k in [('TRI3','rows_tri'),('ALPHA_L1','rows_alpha')]:paths.append(str(save_rows(U,window,name,b[k],dict(status='REUSED_NOT_NEW',input_file=str(f),input_SHA=core.sha(f)))))
  for lane,index,prefix in [('A_temporal','packet_index.json','A'),('C_gene_expression','PACKET_INDEX.json','C')]:
   ip=R/'experiments'/lane/index
   if not ip.exists():continue
   for v in json.loads(ip.read_text())['packets']:
    if v['window']!=window:continue
    p=Path(v['filepath']);seal=p.with_suffix('.seal.json')
    if not p.exists() or not seal.exists():continue
    packet=core.arrays(p);np.testing.assert_array_equal(packet['genes'].astype(str),core.panel());assert float(packet['origin'])<=core.WINDOWS[window]['origin']
    d=packet['delta_gene'];d=np.where(packet['feature_mask'],d,0);rows,t=tilt(U,d);t.update(direction_packet=str(p),direction_SHA=core.sha(p),direction_seal_SHA=core.sha(seal),target_used=False)
    paths.append(str(save_rows(U,window,prefix+'_'+v['variant'],rows,t)))
  folder=R/'experiments/B_composition/sealed'/window
  for p in sorted(folder.glob('*.json')):
   v=json.loads(p.read_text())
   if 'quotas' not in v:continue
   assert not v.get('target_used',False);np.testing.assert_array_equal(v['names'],U['names']);q=np.asarray(v['quotas'],int)
   bp=Path(v['arrays_filepath']);assert core.sha(bp)==v['arrays_sha256']
   with np.load(bp,allow_pickle=False) as ar:rows=ar['rows']
   output_name='B_C_FULL_EXACT' if p.stem=='C_FULL' else 'B_'+p.stem
   paths.append(str(save_rows(U,window,output_name,rows,dict(quota_packet=str(p),quota_SHA=core.sha(p),target_used=False))))
  dest=R/'experiments/selections'/window/('REALIZATION_INDEX_'+str(len(paths))+'.json')
  if not dest.exists():core.json_out(dest,dict(window=window,status='SEALED_BEFORE_TARGET_SCORING',paths=paths,sha={p:core.sha(p) for p in paths},realizer_SHA=core.sha(__file__)))
 print(json.dumps(dict(window=window,paths=paths)),flush=True)
 return paths
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--windows',default='H2,H1,H3');v=a.parse_args()
 for w in v.windows.split(','):prepare(w)
