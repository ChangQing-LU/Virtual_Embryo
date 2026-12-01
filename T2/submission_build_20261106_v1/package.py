"""Freeze a transport bundle after all generation and offline checks finish."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import platform
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
HOME = Path.home()
MODEL = HOME / 'projects/T2/spatial_jepa_20261105_v1'
HEART = HOME / 'result/T2/ztk/runs/t2_matched_20261103_2255/final_heart_E12p5'


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text())


def write(p, v):
    with p.open('x') as f:
        json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


complete = read(ROOT/'COMPLETE.json')
assert complete['manifest_sha256'] == sha(ROOT/'MANIFEST.json')
manifest = read(ROOT/'MANIFEST.json')
validation = read(ROOT/'FORMAT_VALIDATION.json')
assert len(manifest['files']) == len(validation['files']) == 5
assert all(x['pass'] for x in validation['files'])
for r in manifest['files']:
    assert sha(ROOT/'files'/r['file']) == r['sha256']
    assert r['shape'][0] == 2000

dependencies = [MODEL/'SOURCE_LOCK.json',MODEL/'PLAN.json']
for fold in ['embryo','heart_interp','heart_extrap']:
    dependencies.extend(MODEL/'generation'/fold/name for name in ['INPUTS.json','GENERATE_COMPLETE.json'])
dependencies.extend(MODEL/'generation/embryo'/name for name in [
    'graph_jepa_t11.pt','heads_jepa_full_t11.pt','TRANSFORM.npz','COHORT.json','MODELS.json'])
dependencies.extend(HEART/name for name in ['inputs.json','protocol.json','FROZEN.json','GENERATE_COMPLETE.json'])
write(ROOT/'provenance/FROZEN_DEPENDENCIES.json', {
    'captured_utc':datetime.now(timezone.utc).isoformat(),
    'files':[{'path':str(p),'sha256':sha(p)} for p in dependencies],
    'python':sys.version,'platform':platform.platform(),
    'prediction_files_verified':5,'official_uploads':0,
})
paths = sorted(p for p in ROOT.rglob('*') if p.is_file() and p.suffix != '.zip' and p.name != 'BUNDLE_SHA256SUMS.txt')
with (ROOT/'BUNDLE_SHA256SUMS.txt').open('x') as f:
    for p in paths:
        f.write(sha(p)+'  '+p.relative_to(ROOT).as_posix()+'\n')
paths.append(ROOT/'BUNDLE_SHA256SUMS.txt')
archive = ROOT/'T2_submission_20261106.zip'
with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(paths):
        z.write(p,'T2_20261106/'+p.relative_to(ROOT).as_posix())
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for r in manifest['files']:
        payload = z.read('T2_20261106/files/'+r['file'])
        assert hashlib.sha256(payload).hexdigest() == r['sha256']
print(json.dumps({'archive':str(archive),'size_bytes':archive.stat().st_size,
                  'archive_sha256':sha(archive),'entries':len(paths),'five_payload_hashes_pass':True}))
