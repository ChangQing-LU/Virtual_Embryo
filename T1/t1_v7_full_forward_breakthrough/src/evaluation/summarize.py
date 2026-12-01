"""Read-only receipt aggregation. Never generates predictions or recomputes scores.

Numerical aggregation acquires the same shared V7 numeric lock. Output consists
of new unique snapshots under experiments/E_evaluator, never edits main evidence.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import uuid

UTILITY_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
R = Path(__file__).resolve().parents[2]
METRICS = ('DES', 'DCS', 'MMD2', 'CSS')
SIGN = {'DES': 1, 'DCS': 1, 'MMD2': -1, 'CSS': -1}
BASELINES = ('FULL', 'TOPK')


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read_receipts(evidence, suites):
    records, inputs, skipped = [], [], []
    for suite in suites:
        root = evidence / suite
        for path in sorted(root.glob('*/*/*_eval*.json')):
            payload = path.read_bytes()
            obj = json.loads(payload)
            required = ('window','candidate','donor_seed','split','eval_seed','N',
                        'score_protocol','prediction_SHA','evaluator_SHA','target_reference_ID') + METRICS
            if obj.get('status') != 'EXECUTED' or any(k not in obj for k in required):
                skipped.append({'path':str(path),'reason':'not complete EXECUTED receipt'})
                continue
            protocol = obj['score_protocol']
            if protocol not in ('legacy','fixed1000'):
                skipped.append({'path':str(path),'reason':'unrecognized scoring budget'})
                continue
            if any(not isinstance(obj[m],(float,int)) or not math.isfinite(obj[m]) for m in METRICS):
                skipped.append({'path':str(path),'reason':'nonfinite raw metrics'})
                continue
            n = obj['N']
            pm, pc = (1000,1000) if protocol == 'fixed1000' else (min(2000,n),min(1500,n))
            row = {k:obj[k] for k in required}
            row.update(suite=suite, receipt=str(path), receipt_SHA256=digest(payload),
                       prediction_MMD_budget=pm,prediction_CSS_budget=pc,
                       target_MMD_budget=2000,target_CSS_budget=1500,
                       metric_scale='RESEARCH_RAW',independent_biological_validation_replicates=0,
                       independence='technical split/seed only; reused development biology',
                       metric_cache_reused_identical_matrix=obj.get('metric_cache_reused_identical_matrix',False))
            records.append(row)
            inputs.append({'path':str(path),'sha256':digest(payload)})
    return records, inputs, skipped


def family(row):
    return (row['suite'],row['window'],row['donor_seed'],row['score_protocol'],row['evaluator_SHA'],row['prediction_MMD_budget'],row['prediction_CSS_budget'])


def unit(row):
    return family(row)+(row['split'],row['eval_seed'],row['target_reference_ID'])


def candidate_key(row):
    return family(row)+(row['candidate'],row['N'])


def label_base(row):
    if row['candidate']=='FROZEN_FULL':return 'FULL'
    if row['candidate']=='TOPK_W' or row['candidate']=='TOPK_N3000':return 'TOPK'
    return None


def identity_fields(row):
    return {k:row[k] for k in ('suite','window','donor_seed','score_protocol','evaluator_SHA','prediction_MMD_budget','prediction_CSS_budget','candidate','N')}


def aggregate(records):
    # Exact pairing requires split, technical seed, target seal, evaluator hash,
    # donor, suite and budget protocol equality. Cross-budget pairing is forbidden.
    baselines={}
    duplicates=[]
    clean=[]
    seen={}
    for row in records:
        key=unit(row)+(row['candidate'],row['N'])
        if key in seen:
            old=seen[key]
            same=all(old[k]==row[k] for k in METRICS+('prediction_SHA',))
            duplicates.append({'key':list(key),'same':same,'first':old['receipt'],'second':row['receipt']})
            if not same:raise ValueError(f'Conflicting receipts: {old["receipt"]}, {row["receipt"]}')
            continue
        seen[key]=row;clean.append(row)
        baseline=label_base(row)
        if baseline:
            bkey=unit(row)+(baseline,)
            if bkey in baselines and baselines[bkey]['prediction_SHA']!=row['prediction_SHA']:
                raise ValueError(f'Ambiguous {baseline} baseline in same technical unit')
            baselines[bkey]=row
    pairs=[]; missing=[]
    for row in clean:
        for baseline in BASELINES:
            ref=baselines.get(unit(row)+(baseline,))
            if ref is None:
                missing.append(dict(**identity_fields(row),split=row['split'],eval_seed=row['eval_seed'],baseline=baseline))
                continue
            pair=dict(**identity_fields(row),split=row['split'],eval_seed=row['eval_seed'],
                      target_reference_ID=row['target_reference_ID'],baseline=baseline,
                      baseline_candidate=ref['candidate'],baseline_N=ref['N'],
                      receipt=row['receipt'],baseline_receipt=ref['receipt'],
                      metric_scale='RESEARCH_RAW',independence='technical only; not biological')
            for m in METRICS:
                pair[m+'_delta']=row[m]-ref[m]
                pair[m+'_gain']=SIGN[m]*(row[m]-ref[m])
            pair['all_four_nonworse']=all(pair[m+'_gain']>=0 for m in METRICS)
            pair['all_four_strict_better']=all(pair[m+'_gain']>0 for m in METRICS)
            pairs.append(pair)
    grouped=defaultdict(list)
    for row in clean:grouped[candidate_key(row)].append(row)
    paired=defaultdict(list)
    for row in pairs:paired[candidate_key(row)+(row['baseline'],)].append(row)
    summary=[]
    for key,rows in sorted(grouped.items()):
        out=identity_fields(rows[0]); out.update(technical_receipts=len(rows),
             technical_splits=len({r['split'] for r in rows}),technical_seeds=len({r['eval_seed'] for r in rows}),
             biology_independent=False,metric_scale='RESEARCH_RAW')
        signature=sorted((r['split'],r['eval_seed'],r['target_reference_ID']) for r in rows)
        out['unit_set_SHA256']=digest(json.dumps(signature,separators=(',',':')).encode())
        out['complete_frozen_units']=set((r['split'],r['eval_seed']) for r in rows)==set((s,k) for s in (('S1',) if out['score_protocol']=='fixed1000' else ('S1','S2')) for k in (0,1,2))
        for m in METRICS:
            out[m+'_mean']=statistics.fmean(r[m] for r in rows)
            worst=min(rows,key=lambda r:SIGN[m]*r[m])
            out[m+'_worst_raw']=worst[m]
            out[m+'_worst_unit']=f'{worst["split"]}/seed{worst["eval_seed"]}'
        for baseline in BASELINES:
            pp=paired.get(key+(baseline,),[])
            out['vs_'+baseline+'_paired_receipts']=len(pp)
            out['vs_'+baseline+'_coverage_complete']=len(pp)==len(rows)
            out['vs_'+baseline+'_all_four_nonworse_every_unit']=bool(pp) and len(pp)==len(rows) and all(r['all_four_nonworse'] for r in pp)
            for m in METRICS:
                name='vs_'+baseline+'_'+m
                out[name+'_mean_delta']=statistics.fmean(r[m+'_delta'] for r in pp) if pp else None
                out[name+'_mean_gain']=statistics.fmean(r[m+'_gain'] for r in pp) if pp else None
                worst=min(pp,key=lambda r:r[m+'_gain']) if pp else None
                out[name+'_worst_gain']=worst[m+'_gain'] if worst else None
                out[name+'_worst_unit']=f'{worst["split"]}/seed{worst["eval_seed"]}' if worst else None
        summary.append(out)
    # Pareto comparisons require identical scored units, not just similar counts.
    for a in summary:
        comparable=[b for b in summary if family(a)==family(b) and a['unit_set_SHA256']==b['unit_set_SHA256']]
        dominators=[]
        for b in comparable:
            gains=[SIGN[m]*(b[m+'_mean']-a[m+'_mean']) for m in METRICS]
            if all(g>=0 for g in gains) and any(g>0 for g in gains):dominators.append(b['candidate'])
        a['pareto_mean_four_metrics']=not dominators
        a['dominated_by']=';'.join(sorted(dominators))
        a['pareto_comparable_candidates']=len(comparable)
        a['pareto_status']='TECHNICAL_EXPLORATORY' if a['complete_frozen_units'] else 'PARTIAL_RECEIPTS_ONLY'
    return clean,pairs,summary,missing,duplicates


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--suites',default='suite_v1,size_sweep_v1')
    p.add_argument('--output-parent',type=Path,default=R/'experiments/E_evaluator/summaries')
    args=p.parse_args()
    sys.path.insert(0,str(R/'src'))
    import core
    outparent=args.output_parent.resolve()
    if not outparent.is_relative_to((R/'experiments/E_evaluator').resolve()):
        raise ValueError('Summary outputs must remain inside experiments/E_evaluator')
    suites=[s for s in args.suites.split(',') if s]
    if any(Path(s).name!=s for s in suites):raise ValueError('Suite names must be single path components')
    with core.numeric_lock():
        records,inputs,skipped=read_receipts(R/'evidence',suites)
        clean,pairs,summary,missing,duplicates=aggregate(records)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_'+uuid.uuid4().hex[:6]
    out=outparent/stamp;out.mkdir(parents=True,exist_ok=False)
    def csv(name,rows):
        if rows:core.table(out/name,rows)
    csv('RECEIPTS.csv',clean)
    csv('PAIRED_FULL_TOPK.csv',pairs)
    csv('CANDIDATE_SUMMARY.csv',summary)
    csv('PARETO.csv',[r for r in summary if r['pareto_mean_four_metrics']])
    manifest=dict(created_UTC=datetime.now(timezone.utc).isoformat(),source_suites=suites,
        utility_SHA256=UTILITY_SHA256,source_receipts=inputs,receipt_count=len(clean),
        paired_count=len(pairs),candidate_count=len(summary),skipped=skipped,
        missing_paired_units=missing,duplicate_receipts=duplicates,
        all_scores_precomputed=True,new_score_computation=False,main_evidence_readonly=True,
        budget_protocols_separate=True,paired_units='suite/window/donor/budget/evaluator/split/seed/target seal exact',
        raw_delta='candidate minus baseline',oriented_gain='DES,DCS: candidate-baseline; MMD2,CSS: baseline-candidate',
        pareto='mean four raw metrics; identical scored unit sets only; developmental exploratory evidence',
        uncertainty='No biological confidence intervals or independent validation claims; technical split/seed are not biology',
        notes='Snapshots may be partial while main scoring runs; rerun for a fresh unique snapshot after completion')
    core.json_out(out/'MANIFEST.json',manifest)
    print(json.dumps({'output':str(out),'receipts':len(clean),'pairs':len(pairs),'candidates':len(summary),'skipped':len(skipped)},indent=2))


if __name__=='__main__':main()
