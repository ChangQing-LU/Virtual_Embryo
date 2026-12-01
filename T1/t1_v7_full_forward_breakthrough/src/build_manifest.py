"""Freeze current V7 files; never rewrite an existing final manifest."""
import hashlib,json,datetime
from pathlib import Path
R=Path(__file__).resolve().parents[1]
out=R/'ARTIFACT_SHA256.json'
assert not out.exists(),'Final artifact manifest already frozen'
files={}
for p in sorted(R.rglob('*')):
 if not p.is_file() or p.is_symlink() or '__pycache__' in p.parts or p.name=='numeric.lock':continue
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 files[str(p.relative_to(R))]=h.hexdigest()
value=dict(status='FROZEN',created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),algorithm='SHA256',files=files,excluded=['manifest itself','numeric.lock','__pycache__','symlinks'],original_data_policy='read-only; see per-packet input SHA',formal_FULL_SHA256='e2b687f202a279465930d4c0ffd774468792b75bcbc06dee090f68944c7e9411')
with out.open('x') as f:json.dump(value,f,indent=2)
print(json.dumps(dict(manifest=str(out),files=len(files),manifest_SHA256=hashlib.sha256(out.read_bytes()).hexdigest())),flush=True)
