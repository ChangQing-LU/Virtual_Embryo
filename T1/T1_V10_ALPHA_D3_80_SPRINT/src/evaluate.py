"""Frozen historical scorer. No H4 evaluation path. Generation already sealed."""
from common import *
import argparse,gc
sys.path.insert(0,str(V7/'src'))
from evaluation import load
METRICS=('DES','DCS','MMD','CSS')
def evaluate(window,names=None):
    folder=ROOT/'experiments'/window
    assert (folder/'GENERATION_COMPLETE.json').exists(),'Seal prediction generation before viewing target scores'
    paths=[p for p in sorted(folder.glob('*.npz')) if p.with_suffix('.json').exists()
           and 'prediction_SHA' in json.loads(p.with_suffix('.json').read_text()) and (names is None or p.stem in names)]
    for split in ('S1','S2'):
        scorer=load(window,split)
        for p in paths:
            name=p.stem;receipt=ROOT/'evidence/receipts'/window/name;receipt.mkdir(parents=True,exist_ok=True)
            meta=json.loads(p.with_suffix('.json').read_text());assert sha(p)==meta['packet_SHA']
            todo=[s for s in (0,1,2) if not (receipt/f'{split}_seed{s}.json').exists()]
            if not todo:continue
            arr=core.arrays(p);pred=arr['prediction'];assert digest(pred)==meta['prediction_SHA']
            # Exact matrix hash + evaluator + window/split/seed permit reuse; never reuse approximate scores.
            if name=='BASE' and window=='H2':
                for s in todo:
                    old=V8/'evidence/receipts/H2/ALPHA_D3'/f'{split}_eval{s}.json';r=json.loads(old.read_text())
                    assert r['prediction_SHA']==meta['prediction_SHA'] and r['evaluator_SHA']==sha(V7/'src/evaluation/__init__.py')
                    assert r['window']==window and r['split']==split and r['eval_seed']==s
                    assert r['target_reference_ID']==scorer.meta['stats_verified_sha256']
                    assert r['score_protocol']=='legacy' and r['N']==3000
                    assert scorer.mmd_budget==2000 and scorer.css_budget==1500
                    save(receipt/f'{split}_seed{s}.json',dict(status='EXACT_REUSED',window=window,candidate=name,split=split,eval_seed=s,
                        raw=dict(DES=r['DES'],DCS=r['DCS'],MMD=r['MMD2'],CSS=r['CSS']),MMD_components=r['MMD_components'],
                        up_hits=r['up_hits'],down_hits=r['down_hits'],gene_pair_count=r['gene_pair_count'],
                        prediction_SHA=r['prediction_SHA'],reference_SHA=scorer.meta['stats_verified_sha256'],source_receipt=str(old),
                        biological_independent_units='UNKNOWN',evidence_class='DEV'))
                continue
            projected=scorer.project(pred)
            for seed in todo:
                result=scorer.score(pred,projected,seed)
                r=dict(status='EXECUTED',window=window,candidate=name,split=split,eval_seed=seed,**result,
                    prediction_SHA=meta['prediction_SHA'],reference_SHA=scorer.meta['stats_verified_sha256'],
                    evaluator_SHA=sha(V7/'src/evaluation/__init__.py'),evidence_class='DEV',biological_independent_units='UNKNOWN',
                    calibration='RAW_OFFLINE_NOT_OFFICIAL_SKILL',timestamp=now())
                save(receipt/f'{split}_seed{seed}.json',r);print('SCORE',window,name,split,seed,result['raw'],flush=True)
            del pred,projected,arr;gc.collect()
        del scorer;gc.collect()
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('window',choices=['H1','H2','H3']);args=a.parse_args()
    with lock():evaluate(args.window)
