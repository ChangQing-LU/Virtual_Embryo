"""Seal local artifacts and verify hashes. No network or submission capability."""
import datetime,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*args],text=True).strip()
safe=ROOT/'predictions/FINAL_SAFE_CANDIDATE.h5ad'
expected='5330f85b24e5f61f5880a967c78a3dfe935443a9f69dac610f52415e421b9687'
assert sha(safe)==expected
assert not (ROOT/'predictions/FINAL_RESEARCH_CANDIDATE.h5ad').exists()
required=['FINAL_STATUS.md','P3_CANDIDATE_ELIGIBILITY.csv','P3_BASELINE_COMPARISON.csv',
 'LAST_EXPERIMENT_RESULTS.csv','SOURCE_COMPLIANCE.md','TEAM_SUBMISSION_CHECKLIST.md',
 'FINAL_DECISION.md','REPRODUCE.md','FINAL_SAFE_CANDIDATE.json',
 'agents/safe/REBUILD_SAFE_AUDIT.json','agents/last_redteam/LAST_EXPERIMENT_INDEPENDENT_AUDIT.json']
for p in required:assert (ROOT/p).is_file(),p
files=[]
for p in sorted(ROOT.rglob('*')):
 rel=p.relative_to(ROOT)
 if not p.is_file() or '.git' in rel.parts or '__pycache__' in rel.parts or str(rel) in ['MANIFEST.json','SHA256SUMS']:continue
 files.append(dict(path=str(rel),bytes=p.stat().st_size,sha256=sha(p)))
manifest=dict(status='READY_FOR_TEAM_APPROVAL',technical_decision='SAFE_BASELINE_ONLY',
 created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),git_source_commit=git('rev-parse','HEAD'),
 branch=git('branch','--show-current'),git_identity_scope='new sprint source/artifact commit, not original V328 training commit',
 board='T3:bcatenin',target='Mesp1-Cre; Ctnnb1 F/F',stage='E8.75',
 safe_prediction=dict(path='predictions/FINAL_SAFE_CANDIDATE.h5ad',sha256=expected),
 safe_content='zero-response WT fallback; no identified Ctnnb1-specific response',
 formal_team_eligibility='UNVERIFIED',formal_submission_approved=False,
 research_candidate_H5AD='NOT_CREATED_FAILED_SOURCE_GATE',TRANSFER='TRANSFER_NOT_ESTABLISHED',
 new_fit_route_count=1,new_fit_model_count=2,frozen_seeds=[3281811,3281812],
 new_five_axis_scores=0,inherited_local_totals=16,inherited_five_axis_rows=80,
 original_B1_modified=False,hidden_Ctnnb1_read=False,competition_API_calls=0,opt_in_actions=0,uploads=0,scored_submission_actions=0,
 trace_scope='real local source/logs/receipts only; no certification of original Agent autonomous production trajectory',
 files=files,manifest_not_self_hashed=True,SHA256SUMS_scope='all files above plus MANIFEST.json; .git and pycache excluded')
(ROOT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
checks=[(x['sha256'],x['path']) for x in files]+[(sha(ROOT/'MANIFEST.json'),'MANIFEST.json')]
(ROOT/'SHA256SUMS').write_text(''.join(h+'  '+p+'\n' for h,p in checks))
for h,p in checks:assert sha(ROOT/p)==h,p
print(json.dumps(dict(status='PASS',entries=len(checks),safe_sha256=expected,
 manifest_sha256=sha(ROOT/'MANIFEST.json'),sha256sums_sha256=sha(ROOT/'SHA256SUMS'),
 source_commit=manifest['git_source_commit'],no_research_H5AD=True),indent=2))
