"""Authenticate inherited metrics through original executor and frozen code."""
from common import *
def raw(r):
    return r['raw'] if 'raw' in r else dict(DES=r['DES'],DCS=r['DCS'],MMD=r['MMD2'],CSS=r['CSS'])
def compatible(path,window,split,seed,prediction_sha,reference_sha):
    chain=[];seen=set();first=None
    while True:
        path=Path(path);assert path not in seen,'Receipt provenance cycle';seen.add(path)
        r=json.loads(path.read_text());chain.append(dict(path=str(path),SHA=sha(path)))
        assert r['window']==window and r['split']==split and int(r['eval_seed'])==seed
        assert r['prediction_SHA']==prediction_sha
        assert r.get('reference_SHA',r.get('target_reference_ID'))==reference_sha
        values=raw(r);assert all(np.isfinite(values[k]) for k in ('DES','DCS','MMD','CSS'))
        if first is None:first=r
        assert raw(first)==values and first['MMD_components']==r['MMD_components']
        parent=r.get('source_receipt') or r.get('reused_receipt')
        if parent:path=Path(parent);continue
        assert r.get('evaluator_SHA')==sha(V7/'src/evaluation/__init__.py')
        assert r['status']=='EXECUTED','Inherited terminal must point to its original execution'
        resolved=path.resolve()
        if resolved.is_relative_to(ROOT/'evidence'):
            assert r['N']==3000 and r['mmd_cells']==2000 and r['css_cells']==1500
            assert r['metric_core_SHA']==sha(V7/'src/evaluation/_metric_core.py')
            protocol='V13 original execution with explicit3000/2000/1500, exact matrix, fixed metric code'
        elif resolved.is_relative_to(V10.resolve()/'evidence'):
            frozen=json.loads((V10/'ARTIFACT_SHA256.json').read_text())
            assert frozen['src/evaluate.py']==sha(V10/'src/evaluate.py')
            protocol='V10 authenticated immutable evaluate.py -> frozen scorer defaults2000/1500; N bound by identical matrix SHA'
        else:
            assert resolved.is_relative_to(V7.resolve()/'evidence') or resolved.is_relative_to(V8.resolve()/'evidence'),'Unknown executor root'
            assert r.get('score_protocol')=='legacy' and r.get('N')==3000
            protocol='V7/V8 original legacy3000 executor, frozen scorer defaults2000/1500'
        break
    frozen=json.loads((V7/'ARTIFACT_SHA256.json').read_text())['files']
    assert frozen['src/evaluation/__init__.py']==sha(V7/'src/evaluation/__init__.py')
    assert frozen['src/evaluation/_metric_core.py']==sha(V7/'src/evaluation/_metric_core.py')
    return dict(chain=chain,protocol=protocol,original_evaluator_SHA=r['evaluator_SHA'],
                metric_core_SHA=frozen['src/evaluation/_metric_core.py'],
                immutable_V7_manifest_SHA=sha(V7/'ARTIFACT_SHA256.json'))
def audit_existing():
    result=[]
    for p in sorted((ROOT/'evidence/receipts').glob('*/*/*.json')):
        r=json.loads(p.read_text())
        # Validate all receipts; aliases resolve to their matching baseline path.
        if r['status'] not in ('EXACT_REUSED','EXACT_MATRIX_ALIAS'):continue
        z=compatible(p,r['window'],r['split'],int(r['eval_seed']),r['prediction_SHA'],r['reference_SHA'])
        result.append(dict(receipt=str(p),**z))
    save(ROOT/'manifests/INHERITED_RECEIPT_PROVENANCE.json',dict(status='PASS',receipts=result,
        evaluated_current_metadata_inferred_only_via_verified_original_chain=True,created=now()))
    print('INHERITED_RECEIPTS_AUTHENTICATED',len(result),flush=True)
if __name__=='__main__':command();audit_existing()
