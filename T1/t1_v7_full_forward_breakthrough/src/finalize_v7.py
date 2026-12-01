"""Aggregate executed results only, preserve raw technical units and exact pairs."""
import csv,json,statistics,collections,datetime,argparse
from pathlib import Path
R=Path(__file__).resolve().parents[1];MS=('DES','DCS','MMD2','CSS')
def csvout(p,rows):
 assert rows
 with Path(p).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for z in rows for k in z)));w.writeheader();w.writerows(rows)
def main():
 rr=[]
 for suite in ('suite_v1','size_sweep_v1','stability_donor1','stability_donor2'):
  for p in sorted((R/'evidence'/suite).glob('*/*/*_eval*.json')):
   z=json.loads(p.read_text());z.update(suite=suite,receipt_file=str(p.relative_to(R)));rr.append(z)
 missing=[]
 for w in ('H1','H2','H3'):
  ps=[p for p in (R/'experiments/selections'/w).glob('*.npz') if not p.stem.startswith('TOPK_N')]
  if w=='H2':ps+=list((R/'experiments/D_distribution').glob('H2_D*.npz'))
  for p in ps:
   if not p.with_suffix('.seal.json').exists():continue
   for sp in ('S1','S2'):
    for s in (0,1,2):
     q=R/'evidence/suite_v1'/w/p.stem/f'{sp}_eval{s}.json'
     if not q.exists():missing.append(str(q.relative_to(R)))
  for c in ['FROZEN_FULL']+[f'TOPK_N{n}' for n in (1000,1500,2000,2500,3000,3500,4000,4500,5000,5118)]:
   for s in (0,1,2):
    q=R/'evidence/size_sweep_v1'/w/c/f'S1_eval{s}.json'
    if not q.exists():missing.append(str(q.relative_to(R)))
 assert not missing,missing
 groups=collections.defaultdict(list)
 for z in rr:groups[(z['suite'],z['window'],z['candidate'],z['donor_seed'],z['score_protocol'])].append(z)
 agg=[]
 for key,ds in sorted(groups.items()):
  o=dict(zip(('suite','window','candidate','donor_seed','score_protocol'),key));o.update(units=len(ds),N=ds[0]['N'],independence='technical only; not independent embryos')
  for m in MS:o[m]=statistics.mean(z[m] for z in ds);o[m+'_min']=min(z[m] for z in ds);o[m+'_max']=max(z[m] for z in ds);o[m+'_technical_SD']=statistics.stdev(z[m] for z in ds) if len(ds)>1 else 0
  agg.append(o)
 idx={(z['suite'],z['window'],z['donor_seed'],z['split'],z['eval_seed'],z['score_protocol'],z['candidate']):z for z in rr};pairs=[]
 for z in rr:
  for base in ('FROZEN_FULL','TOPK_W','TOPK_N3000'):
   k=(z['suite'],z['window'],z['donor_seed'],z['split'],z['eval_seed'],z['score_protocol'],base)
   if base==z['candidate'] or k not in idx:continue
   b=idx[k];assert b['target_reference_ID']==z['target_reference_ID'] and b['evaluator_SHA']==z['evaluator_SHA']
   p={k:z[k] for k in ('suite','window','candidate','donor_seed','split','eval_seed','score_protocol')};p.update(baseline=base,prediction_SHA=z['prediction_SHA'],baseline_prediction_SHA=b['prediction_SHA'],target_reference_ID=z['target_reference_ID']);gg=[]
   for m in MS:
    p['delta_'+m]=z[m]-b[m];p['gain_'+m]=p['delta_'+m]*(1 if m in ('DES','DCS') else -1);gg.append(p['gain_'+m])
    if m in ('MMD2','CSS'):p[m+'_relative_reduction']=p['gain_'+m]/b[m] if b[m]>0 else None
   p['Pareto_dominates']=all(g>=-1e-12 for g in gg) and any(g>1e-12 for g in gg);pairs.append(p)
 d3=[]
 for d in (0,1,2):
  ds=[p for p in pairs if p['window']=='H2' and p['candidate']=='H2_D3_COVARIANCE_ONLY' and p['baseline']=='FROZEN_FULL' and p['donor_seed']==d];assert len(ds)==6
  o=dict(donor_seed=d,units=len(ds),Pareto_units=sum(p['Pareto_dominates'] for p in ds))
  for m in MS:o['mean_gain_'+m]=statistics.mean(p['gain_'+m] for p in ds);o['worst_gain_'+m]=min(p['gain_'+m] for p in ds)
  d3.append(o)
 for filename,rows in [('REAL_FOUR_METRIC_RECEIPTS.csv',rr),('MODEL_COMPARISON.csv',agg),('PAIRED_FOUR_METRICS.csv',pairs),('D3_TECHNICAL_STABILITY.csv',d3)]:csvout(R/'evidence'/filename,rows)
 decision=dict(decision='INSUFFICIENT_EVIDENCE_KEEP_FULL',formal_model='FULL_FORWARD',formal_SHA256='e2b687f202a279465930d4c0ffd774468792b75bcbc06dee090f68944c7e9411',new_formal_H4=False,official_calls=0,hidden_E12_5_access=False,receipts=len(rr),missing=0,new_fitted_families=7,D3_technical_stability=d3,limitations='H2 development counterfactual and technical stability; no independent two-day biological validation')
 with (R/'manifests/FINAL_DECISION.json').open('x') as f:json.dump(decision,f,indent=2)
 with (R/'manifests/COVERAGE_FINAL.json').open('x') as f:json.dump(dict(receipts=len(rr),missing=[]),f,indent=2)
 text=['# Bioelpis T1 V7 实测总报告','',datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),'', '**正式唯一选择：FULL_FORWARD。INSUFFICIENT_EVIDENCE_KEEP_FULL。**','',f'已实际完成五路研发、两轮有界修正、三个历史窗口，以及 {len(rr)} 个真实四指标评分回执。H2 协方差-only 增量保留为开发发现，尚不能宣称 E12.5 超过 FULL。','', '|窗口|donor0 模型|DES ↑|DCS ↑|MMD² ↓|CSS ↓|','|---|---|---:|---:|---:|---:|']
 selected=('FROZEN_FULL','TOPK_W','ALPHA_L1','A_context_rank4','A2_source_uncertainty_EB','B_B1_TIE_RANK','B_B2_HIERARCHICAL','C_gene_context_ridge32','C_module4_residual32','H2_D1_DIAGONAL','H2_D2_LOWRANK','H2_D3_COVARIANCE_ONLY')
 for z in agg:
  if z['suite']=='suite_v1' and z['candidate'] in selected:text.append('|'+z['window']+'|'+z['candidate']+'|'+'|'.join(f'{z[m]:.7f}' for m in MS)+'|')
 text+=['','表中为 S1/S2×eval0/1/2 均值。全部是本地原始指标，不能换算成官方 Headline。全部逐格值、五尺度、配对变化和最坏退化保留于 evidence/。','','## D3 三个 emission donor seed 的完整配对实测','','|seed|格子|Pareto 格子|平均 ΔDES|平均 ΔDCS|平均 MMD² 下降|平均 CSS 下降|','|---|---:|---:|---:|---:|---:|---:|']
 for z in d3:text.append('|'+str(z['donor_seed'])+'|6|'+str(z['Pareto_units'])+'|'+'|'.join(f'{z["mean_gain_"+m]:.8f}' for m in MS)+'|')
 text+=['','正 gain 均表示改善。Emission seed、细胞 split、评分 RNG 都不是独立胚胎。各 seed 最坏退化见 D3_TECHNICAL_STABILITY.csv。','',(R/'configs/REPORT_BODY.md').read_text()]
 with (R/'MASTER_REPORT_V7.md').open('x') as f:f.write(chr(10).join(text)+chr(10))
 print(json.dumps(decision,indent=2),flush=True)
if __name__=='__main__':main()
