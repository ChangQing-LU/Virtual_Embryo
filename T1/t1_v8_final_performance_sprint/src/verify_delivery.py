"""Verify actual V8 matrices, matched receipts and immutable artifact hashes.

No scorer invocation; never opens hidden target data.
"""
import argparse, ast, collections, hashlib, json, os
from pathlib import Path

R = Path(__file__).resolve().parents[1]

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()

def check_artifact_manifest():
    p = R/'ARTIFACT_SHA256_V8.json'
    if not p.exists():
        return 'NOT_YET_FROZEN'
    z = json.loads(p.read_text())
    for name, meta in z['files'].items():
        q = R/name
        assert q.exists(), name
        assert sha(q) == meta['SHA256'], name
        if 'symlink_target' in meta:
            assert q.is_symlink() and os.readlink(q) == meta['symlink_target'], name
    return len(z['files'])

def main():
    ap = argparse.ArgumentParser();ap.add_argument('--freeze', action='store_true');args = ap.parse_args()
    from v8lib import core, digest
    import numpy as np
    import anndata as ad
    protocol = json.loads((R/'configs/EXPERIMENT_PROTOCOL.json').read_text())
    for name, expected in protocol['input_SHA'].items():
        assert sha(R.parent/name) == expected, name
    for p in (R/'src').rglob('*.py'):
        ast.parse(p.read_text(), filename=str(p))
    # Keep both actual numerical source versions. Only receipt-cache reuse changed.
    versions = {sha(p) for p in (R/'src').rglob('*.py')}
    versions.update(sha(p) for p in (R/'manifests/source_versions').glob('*.py'))
    seals = {}
    with core.numeric_lock():
        for p in sorted((R/'predictions').glob('*/*.seal.json')):
            z = json.loads(p.read_text());packet = p.with_suffix('').with_suffix('.npz')
            assert sha(packet) == z['packet_SHA'], str(packet)
            assert z['target_used'] is False
            assert z['cutoff'] == core.WINDOWS[z['window']]['origin']
            assert all(h in versions for h in z['code_SHA'].values()), str(p)
            with np.load(packet, allow_pickle=False) as a:
                x = a['prediction'];ids = a['ids'];rows = a['rows']
            assert digest(x) == z['prediction_SHA']
            assert len(set(rows)) == len(set(ids)) == len(x) == 3000
            assert np.array_equal(ids, np.sort(ids, kind='stable'))
            iv = core.integrity(x, ids)
            assert iv['CP10K_max_abs_error'] < .01
            seals[(z['window'], z['candidate'])] = z
            del x
        for p in sorted((R/'predictions').glob('*/*.h5ad.json')):
            z = json.loads(p.read_text());q = p.with_suffix('')
            assert sha(q) == z['SHA256']
            a = ad.read_h5ad(q, backed='r')
            assert a.shape == (3000,32285)
            np.testing.assert_array_equal(np.asarray(a.var_names,str), core.panel())
            assert a.obs_names.is_unique
            # Streaming hash preserves dense canonical row order without a full copy.
            h = hashlib.sha256()
            for lo in range(0,len(a),128):
                x = a.X[lo:lo+128]
                if hasattr(x,'toarray'): x = x.toarray()
                assert x.dtype == np.float32 and np.isfinite(x).all() and (x>=0).all()
                h.update(np.ascontiguousarray(x).tobytes())
            a.file.close()
            assert h.hexdigest() == z['matrix_SHA']
    rr = [json.loads(p.read_text()) for p in sorted((R/'evidence/receipts').glob('*/*/*_eval*.json'))]
    assert len(rr) == 174, len(rr)
    counts = collections.Counter((z['window'],z['candidate']) for z in rr)
    assert len(counts) == 29 and set(counts.values()) == {6}
    evaluator = sha(R.parent/'t1_v7_full_forward_breakthrough/src/evaluation/__init__.py')
    units = set()
    for z in rr:
        key = (z['window'],z['candidate'],z['split'],z['eval_seed'])
        assert key not in units; units.add(key)
        assert z['window'] in ('H1','H2','H3')
        assert z['prediction_SHA'] == seals[(z['window'],z['candidate'])]['prediction_SHA']
        assert z['evaluator_SHA'] == evaluator and z['score_protocol'] == 'legacy'
        assert z['N'] == 3000 and z['split'] in ('S1','S2') and z['eval_seed'] in (0,1,2)
        assert all(np.isfinite(z[k]) for k in ('DES','DCS','MMD2','CSS'))
        if z['status'] == 'REUSED':
            old = json.loads(Path(z['reused_receipt']).read_text())
            for k in ('DES','DCS','MMD2','CSS','prediction_SHA','evaluator_SHA','target_reference_ID','split','eval_seed'):
                assert old[k] == z[k], (key,k)
    for w in ('H1','H2','H3'):
        for sp in ('S1','S2'):
            assert len({z['target_reference_ID'] for z in rr if z['window']==w and z['split']==sp}) == 1
    for p in json.loads((R/'manifests/H4_FROZEN_BASELINES.json').read_text()):
        assert sha(p['path']) == p['SHA256']
    assert (R/'predictions/H2/ALPHA_D3.h5ad.json').exists()
    assert len(list((R/'predictions/H4').glob('*EXPLORATORY.h5ad.json'))) == 2
    assert not (R/'predictions/H4/H4_B1_D3_EXPLORATORY.h5ad').exists()
    decision = json.loads((R/'manifests/FINAL_DECISION.json').read_text())
    assert decision['formal_model'] == 'FULL_FORWARD' and decision['official_calls'] == 0
    result = dict(status='PASS',receipt_count=len(rr),candidate_groups=len(counts),sealed_matrices=len(seals),
                  evaluator_SHA=evaluator,full_frozen_SHA=protocol['input_SHA'][next(k for k in protocol['input_SHA'] if 'A_FROZEN_FULL.h5ad' in k)],
                  hidden_target_opened=False,official_calls=0)
    result['artifact_manifest_verified_files'] = check_artifact_manifest()
    if args.freeze:
        assert not (R/'ARTIFACT_SHA256_V8.json').exists(), 'Never overwrite a frozen manifest'
        core.json_out(R/'manifests/DELIVERY_VERIFICATION.json',result)
        paths = sorted(p for p in R.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in ('numeric.lock','ARTIFACT_SHA256_V8.json'))
        files = {}
        for p in paths:
            v = dict(SHA256=sha(p),bytes=p.stat().st_size)
            if p.is_symlink():v['symlink_target']=os.readlink(p)
            files[str(p.relative_to(R))] = v
        core.json_out(R/'ARTIFACT_SHA256_V8.json',dict(version='V8',files=files))
        result['artifact_manifest_verified_files']=check_artifact_manifest()
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)

if __name__ == '__main__': main()
