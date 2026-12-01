"""Verify file hashes, complete score grids, paired claims and H5AD bytes."""
import sys,json,csv,hashlib,collections,ast,datetime
from pathlib import Path
R=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 expected='e2b687f202a279465930d4c0ffd774468792b75bcbc06dee090f68944c7e9411'
 full=R.parent/'t1_failure_root_cause_audit/predictions/E12_5_research/10.5_to_12.5/A_FROZEN_FULL/RESEARCH_ONLY_A_FROZEN_FULL.h5ad'
 assert sha(full)==expected
 decision=json.loads((R/'manifests/FINAL_DECISION.json').read_text());rr=list(csv.DictReader((R/'evidence/REAL_FOUR_METRIC_RECEIPTS.csv').open()));assert len(rr)==decision['receipts']==531
 unique=set();groups=collections.Counter()
 for row in rr:
  key=tuple(row[k] for k in ('suite','window','candidate','donor_seed','split','eval_seed','score_protocol'));assert key not in unique;unique.add(key);groups[(row['suite'],row['window'],row['candidate'],row['donor_seed'])]+=1
  z=json.loads((R/row['receipt_file']).read_text());assert z['status']=='EXECUTED'
  for k in ('DES','DCS','MMD2','CSS','prediction_SHA','packet_SHA'):assert str(z[k])==row[k]
  assert z['target_reference_ID'] and len(z['MMD_components'])==5
 for key,n in groups.items():assert n==(3 if key[0]=='size_sweep_v1' else 6),(key,n)
 d3=list(csv.DictReader((R/'evidence/D3_TECHNICAL_STABILITY.csv').open()));assert len(d3)==3
 for z in d3:
  assert int(z['units'])==int(z['Pareto_units'])==6
  for m in ('DES','DCS','MMD2','CSS'):assert float(z['worst_gain_'+m])>0
 manifest=json.loads((R/'predictions/H2/H2_D3_COVARIANCE_ONLY.manifest.json').read_text());assert sha(manifest['H5AD'])==manifest['H5AD_SHA256'];assert manifest['gene_order_validation'] and manifest['checks']['unique_donors']==3000
 assert {z['prediction_SHA'] for z in rr if z['suite']=='suite_v1' and z['candidate']=='H2_D3_COVARIANCE_ONLY'}=={manifest['matrix_SHA256']}
 for path in (R/'src').rglob('*.py'):ast.parse(path.read_text(),filename=str(path))
 seals=list((R/'experiments/selections').glob('*/*.seal.json'))+list((R/'experiments/D_distribution').glob('H2_D*.seal.json'))+list((R/'experiments/D_distribution/stability').glob('*/*.seal.json'))
 for p in seals:
  packet=p.with_name(p.name.replace('.seal.json','.npz'));s=json.loads(p.read_text());digest=sha(packet);assert digest in (s.get('NPZ_SHA256'),s.get('sha256')),p
 artifacts=R/'ARTIFACT_SHA256.json'
 if artifacts.exists():
  a=json.loads(artifacts.read_text())
  for relative,digest in a['files'].items():assert sha(R/relative)==digest,relative
 print(json.dumps(dict(status='PASS',verified_receipts=len(rr),complete_groups=len(groups),D3_Pareto_units=18,seals_verified=len(seals),FULL_SHA256=expected,H5AD_SHA256=manifest['H5AD_SHA256'],timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),independence='technical evidence only; no independent biological promotion',artifact_manifest_verified=artifacts.exists()),indent=2),flush=True)
if __name__=='__main__':main()
