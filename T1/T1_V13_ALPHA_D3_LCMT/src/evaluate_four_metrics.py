"""Frozen historical scorer only, after prediction seal. Never supports H4."""
from common import *
import argparse,gc,time
sys.path.insert(0,str(V7/'src'))
from evaluation import load as load_scorer
from receipt_provenance import compatible
def validate_receipt(p,meta,scorer,window,name,split,seed):
    z=json.loads(p.read_text())
    assert (z['window'],z['candidate'],z['split'],int(z['eval_seed']))==(window,name,split,seed)
    assert z['prediction_SHA']==meta['prediction_SHA'] and z['reference_SHA']==scorer.meta['stats_verified_sha256']
    assert z['evaluator_SHA']==sha(V7/'src/evaluation/__init__.py') and z['metric_core_SHA']==sha(V7/'src/evaluation/_metric_core.py')
    assert z['N']==3000 and z['mmd_cells']==2000 and z['css_cells']==1500
    assert all(np.isfinite(z['raw'][k]) for k in ('DES','DCS','MMD','CSS')) and len(z['MMD_components'])==5
    return z
def prior_receipts(window):
    index={}
    for p in sorted((V10/'evidence/receipts'/window).glob('*/*.json')):
        r=json.loads(p.read_text())
        if r.get('evaluator_SHA') not in (None,sha(V7/'src/evaluation/__init__.py')):continue
        if 'prediction_SHA' in r and 'raw' in r:index[(r['prediction_SHA'],r['split'],int(r['eval_seed']))]=(p,r)
    # V8 receipts retain evaluator hash and legacy protocol, including reused V10 BASE.
    for p in sorted((V8/'evidence/receipts'/window).glob('*/*.json')):
        r=json.loads(p.read_text())
        if r.get('evaluator_SHA')!=sha(V7/'src/evaluation/__init__.py') or r.get('score_protocol')!='legacy':continue
        if r.get('N')!=3000:continue
        index.setdefault((r['prediction_SHA'],r['split'],int(r['eval_seed'])),(p,r))
    return index
def main(window):
    folder=ROOT/'experiments'/window
    assert (folder/'GENERATION_COMPLETE.json').exists()
    freeze=json.loads((folder/'GENERATION_COMPLETE.json').read_text())
    for name,h in freeze['packets'].items():assert sha(folder/name)==h
    for name,h in freeze['alias_files'].items():assert sha(folder/name)==h
    if window in ('H1','H3'):
        static=json.loads((folder/'STATIC_CONTROL_SEAL.json').read_text())
        assert sha(folder/'ZERO_SOURCE_EXPRESSION.npz')==static['packet_SHA']
        assert sha(folder/'FULL_TOPK_D3.alias.json')==static['alias_SHA']
    allowed_packets=set(freeze['packets']);allowed_aliases=set(freeze['alias_files'])
    if window in ('H1','H3'):
        allowed_packets.add('ZERO_SOURCE_EXPRESSION.npz');allowed_aliases.add('FULL_TOPK_D3.alias.json')
    repair=folder/'FRONTIER_REPAIR_SEAL.json'
    if repair.exists():
        rz=json.loads(repair.read_text())
        for n,h in rz['packets'].items():assert sha(folder/n)==h
        for n,h in rz['aliases'].items():assert sha(folder/n)==h
        allowed_packets.update(rz['packets']);allowed_aliases.update(rz['aliases'])
    assert {p.name for p in folder.glob('*.npz')}==allowed_packets,'Unsealed prediction packet'
    assert {p.name for p in folder.glob('*.alias.json')}==allowed_aliases,'Unsealed prediction alias'
    paths=[folder/n for n in sorted(allowed_packets)];prior=prior_receipts(window)
    for split in ('S1','S2'):
        scorer=load_scorer(window,split)
        for path in paths:
            meta=json.loads(path.with_suffix('.json').read_text());assert sha(path)==meta['packet_SHA']
            name=path.stem;out=ROOT/'evidence/receipts'/window/name;out.mkdir(parents=True,exist_ok=True)
            todo=[]
            for seed in (0,1,2):
                receipt=out/f'{split}_seed{seed}.json'
                if receipt.exists():validate_receipt(receipt,meta,scorer,window,name,split,seed)
                else:todo.append(seed)
            if not todo:continue
            a=load(path);p=a['prediction'];assert digest(p)==meta['prediction_SHA']
            assert p.shape==(3000,32285) and p.dtype==np.float32
            np.testing.assert_array_equal(a['ids'],np.sort(a['ids'],kind='stable'))
            proj=None
            for seed in todo:
                start=time.monotonic();key=(meta['prediction_SHA'],split,seed)
                if key in prior:
                    prev,oldr=prior[key]
                    ref=oldr.get('reference_SHA',oldr.get('target_reference_ID'))
                    assert ref==scorer.meta['stats_verified_sha256']
                    ancestry=compatible(prev,window,split,seed,meta['prediction_SHA'],ref)
                    if 'raw' in oldr:
                        fields={k:oldr[k] for k in ('raw','MMD_components','up_hits','down_hits','gene_pair_count')}
                    else:
                        fields=dict(raw=dict(DES=oldr['DES'],DCS=oldr['DCS'],MMD=oldr['MMD2'],CSS=oldr['CSS']),
                            **{k:oldr[k] for k in ('MMD_components','up_hits','down_hits','gene_pair_count')})
                    result=dict(status='EXACT_REUSED',reused_receipt=str(prev),reused_receipt_SHA=sha(prev),verified_original_provenance=ancestry,**fields)
                else:
                    if proj is None:proj=scorer.project(p)
                    result=dict(status='EXECUTED',**scorer.score(p,proj,seed))
                save(out/f'{split}_seed{seed}.json',dict(window=window,candidate=name,split=split,eval_seed=seed,
                    prediction_SHA=meta['prediction_SHA'],reference_SHA=scorer.meta['stats_verified_sha256'],
                    evaluator_SHA=sha(V7/'src/evaluation/__init__.py'),metric_core_SHA=sha(V7/'src/evaluation/_metric_core.py'),
                    N=3000,mmd_cells=2000,css_cells=1500,evidence_class='DEV',independence='Technical cell splits/RNG; UNKNOWN biological sample identities',
                    runtime_seconds=time.monotonic()-start,created=now(),**result))
                print('SCORE',window,name,split,seed,result['status'],result['raw'],flush=True)
            del p,a,proj;gc.collect()
        # Explicit identity/fallback aliases share a verified matrix, no re-scoring.
        for alias in [folder/n for n in sorted(allowed_aliases)]:
            z=json.loads(alias.read_text());name=z['candidate'];out=ROOT/'evidence/receipts'/window/name;out.mkdir(parents=True,exist_ok=True)
            for seed in (0,1,2):
                dest=out/f'{split}_seed{seed}.json'
                if dest.exists():validate_receipt(dest,z,scorer,window,name,split,seed);continue
                basefile=ROOT/'evidence/receipts'/window/z['alias']/f'{split}_seed{seed}.json'
                r=json.loads(basefile.read_text());assert r['prediction_SHA']==z['prediction_SHA']
                r.update(candidate=name,status='EXACT_MATRIX_ALIAS',selector_status=z['status'],reused_receipt=str(basefile),reused_receipt_SHA=sha(basefile))
                save(dest,r)
        del scorer;gc.collect()
    print('EVALUATION_COMPLETE',window,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('window',choices=['H1','H2','H3']);args=a.parse_args();command()
    with lock():main(args.window)

