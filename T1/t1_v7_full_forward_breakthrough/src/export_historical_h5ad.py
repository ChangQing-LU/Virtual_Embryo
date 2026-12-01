"""Export only fully scored historical matrices with byte-checked round trip."""
import sys,json,argparse,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import core
import numpy as np
def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def export(packet,window,folder='suite_v1'):
 import pandas as pd
 import anndata as ad
 from scipy import sparse
 packet=Path(packet);name=packet.stem;base=core.ROOT/'evidence'/folder/window/name
 receipts=[base/f'{sp}_eval{i}.json' for sp in ('S1','S2') for i in (0,1,2)]
 if not all(p.exists() for p in receipts):raise RuntimeError('Full six-cell technical metric grid required before artifact export')
 scores=[json.loads(p.read_text()) for p in receipts];assert all(s['packet_SHA']==core.sha(packet) for s in scores)
 out=core.ROOT/'predictions'/window/(name+'.h5ad')
 if out.exists():raise FileExistsError(out)
 with core.numeric_lock():
  U=core.unit(window)
  with np.load(packet,allow_pickle=False) as z:
   rows=z['rows'].astype(int);generated='prediction' in z.files
   p=z['prediction'] if generated else U['x'][rows].toarray().astype('f4')
  ids=np.asarray(U['ids'])[rows].astype(str);order=np.argsort(ids,kind='stable');rows=rows[order];p=p[order];ids=ids[order]
  checks=core.integrity(p,ids);digest=array_sha(p);assert all(s['prediction_SHA']==digest for s in scores)
  assert len(set(ids))==len(ids);genes=core.panel();out.parent.mkdir(parents=True,exist_ok=True)
  obs=pd.DataFrame(dict(source_row=rows,source_donor_id=ids,fine_state=np.asarray(U['raw_labels'])[rows].astype(str),origin_cutoff=core.WINDOWS[window]['origin'],candidate=name,expression_status='SYNTHETIC_SOURCE_DERIVED' if generated and name!='H2_D_IDENTITY' else 'UNEDITED_SOURCE'),index=ids)
  data=ad.AnnData(X=sparse.csr_matrix(p),obs=obs,var=pd.DataFrame(index=genes))
  data.uns['V7_provenance']=dict(window=window,packet_SHA=core.sha(packet),matrix_SHA=digest,source_SHA=U['binding']['sha256'],scope='HISTORICAL_RESEARCH_ONLY_NOT_OFFICIAL_SUBMISSION',generated_expression=generated)
  data.write_h5ad(out,compression='gzip');del data
  verify=ad.read_h5ad(out);back=verify.X.toarray() if sparse.issparse(verify.X) else np.asarray(verify.X)
  assert array_sha(back)==digest;np.testing.assert_array_equal(verify.var_names.to_numpy(str),genes);np.testing.assert_array_equal(verify.obs_names.to_numpy(str),ids)
  if not generated:assert np.array_equal(p,U['x'][rows].toarray())
  manifest=dict(status='EXECUTED_EXPORTED_AND_ROUNDTRIP_VERIFIED',window=window,candidate=name,H5AD=str(out),H5AD_SHA256=core.sha(out),matrix_SHA256=digest,packet_SHA256=core.sha(packet),source_SHA256=U['binding']['sha256'],code_SHA256=core.sha(__file__),checks=checks,gene_order_validation=True,unique_source_anchors=len(set(ids)),expression_source_reconstruction='EXACT' if not generated else 'SOURCE_DERIVED_GENERATIVE_TRANSFORM; see sealed D trace',receipt_files=[str(p) for p in receipts],official_calls=0,promotion='NOT_PROMOTED; historical research artifact only')
  core.json_out(out.with_suffix('.manifest.json'),manifest);print(json.dumps(manifest),flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--packet',required=True);a.add_argument('--window',required=True);a.add_argument('--folder',default='suite_v1');v=a.parse_args();export(v.packet,v.window,v.folder)
