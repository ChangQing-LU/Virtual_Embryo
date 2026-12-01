"""Aggregate actual receipts, factorial interactions, gates and final decision."""
import csv,json,statistics,collections,datetime
from pathlib import Path
R=Path(__file__).resolve().parents[1];MS=('DES','DCS','MMD2','CSS')
def table(path,rr):
 assert rr
 with Path(path).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rr for k in r)));w.writeheader();w.writerows(rr)
def mean(ds,m):return statistics.mean(z[m] for z in ds)
def main():
 rr=[]
 for p in sorted((R/'evidence/receipts').glob('*/*/*_eval*.json')):
  z=json.loads(p.read_text());z['receipt_file']=str(p.relative_to(R));rr.append(z)
 groups=collections.defaultdict(list)
 for z in rr:groups[(z['window'],z['candidate'])].append(z)
 required={'H1':['FULL','TOPK','FULL_D3','TOPK_D3','FULL_CLOSURE_CONTROL','TOPK_CLOSURE_CONTROL'],'H2':['FULL','TOPK','TRI3','ALPHA','FULL_D3','TOPK_D3','TRI3_D3','ALPHA_D3','FULL_NO_COV','FULL_D3_MEAN_CONTROL','ALPHA_DONOR1','ALPHA_D3_DONOR1','ALPHA_DONOR2','ALPHA_D3_DONOR2'],'H3':['FULL','TOPK','B1','FULL_D3','TOPK_D3','B1_D3','FULL_CLOSURE_CONTROL','TOPK_CLOSURE_CONTROL','B1_CLOSURE_CONTROL']}
 missing=[(w,c,len(groups[(w,c)])) for w,cc in required.items() for c in cc if len(groups[(w,c)])!=6]
 print(json.dumps(dict(receipts=len(rr),groups=len(groups),missing=missing)),flush=True)
 if missing:return
 assert (R/'manifests/H4_GENERATION_COMPLETE.json').exists(),'H4 still executing'
 summary=[]
 for (w,c),ds in sorted(groups.items()):
  v=dict(window=w,candidate=c,units=len(ds),status='REUSED' if all(z['status']=='REUSED' for z in ds) else 'EXECUTED',evidence_class='DEV',biological_independent_units='UNKNOWN',source_cutoff={'H1':8.5,'H2':9.5,'H3':8.5}[w])
  for m in MS:v[m]=mean(ds,m);v[m+'_min']=min(z[m] for z in ds);v[m+'_max']=max(z[m] for z in ds)
  summary.append(v)
 idx={(z['window'],z['candidate'],z['split'],z['eval_seed']):z for z in rr};paired=[]
 for z in rr:
  baselines=(f'ALPHA_DONOR{z["donor_seed"]}',) if z['donor_seed']>0 else ('FULL','TOPK','TRI3','ALPHA','B1')
  for base in baselines:
   key=(z['window'],base,z['split'],z['eval_seed'])
   if key not in idx or base==z['candidate']:continue
   b=idx[key];assert b['evaluator_SHA']==z['evaluator_SHA'] and b['target_reference_ID']==z['target_reference_ID'] and b['donor_seed']==z['donor_seed']
   v={k:z[k] for k in ('window','candidate','donor_seed','split','eval_seed','evidence_class','status')};v.update(baseline=base,prediction_SHA=z['prediction_SHA'],baseline_prediction_SHA=b['prediction_SHA'],target_reference_ID=z['target_reference_ID'])
   gg=[]
   for m in MS:
    d=z[m]-b[m];g=d if m in ('DES','DCS') else -d;v['delta_'+m]=d;v['gain_'+m]=g;gg.append(g)
    if m in ('MMD2','CSS'):v[m+'_relative_reduction']=g/b[m] if b[m]>0 else None
   v['Pareto']=all(g>=-1e-12 for g in gg) and any(g>1e-12 for g in gg);v['MMD_scale_gains']=[b['MMD_components'][i]-z['MMD_components'][i] for i in range(5)];v['up_hits_delta']=z['up_hits']-b['up_hits'];v['down_hits_delta']=z['down_hits']-b['down_hits'];paired.append(v)
 table(R/'evidence/PAIRED_FOUR_METRICS.csv',paired);table(R/'evidence/ALL_FOUR_METRICS.csv',rr);table(R/'evidence/MODEL_SUMMARY.csv',summary)
 table(R/'evidence/EMISSION_D3_FACTORIAL.csv',[z for z in summary if z['window']=='H2' and z['candidate'] in ('FULL','TOPK','TRI3','ALPHA','FULL_D3','TOPK_D3','TRI3_D3','ALPHA_D3')])
 table(R/'evidence/B1_D3_H3.csv',[z for z in summary if z['window']=='H3'])
 table(R/'evidence/D3_HORIZON_TRANSFER.csv',[z for z in summary if z['candidate'] in ('FULL','TOPK','B1','FULL_D3','TOPK_D3','B1_D3')])
 interaction=[]
 for selector in ('FULL','TOPK','TRI3','ALPHA'):
  for sp in ('S1','S2'):
   for seed in (0,1,2):
    b=idx[('H2',selector,sp,seed)];d=idx[('H2',selector+'_D3',sp,seed)];f=idx[('H2','FULL',sp,seed)];fd=idx[('H2','FULL_D3',sp,seed)]
    v=dict(selector=selector,split=sp,eval_seed=seed,definition='raw metric; interaction=(selector_D3-selector)-(FULL_D3-FULL); no biological causal significance implied')
    for m in MS:v['selector_main_'+m]=b[m]-f[m];v['D3_main_'+m]=fd[m]-f[m];v['D3_matched_'+m]=d[m]-b[m];v['interaction_'+m]=(d[m]-b[m])-(fd[m]-f[m])
    interaction.append(v)
 table(R/'evidence/FACTORIAL_INTERACTIONS.csv',interaction)
 rank=[];gates=[]
 for (w,c),ds in sorted(groups.items()):
  if '_DONOR' in c:continue
  peers=[x for x in summary if x['window']==w and '_DONOR' not in x['candidate']];own=next(x for x in peers if x['candidate']==c);dominated=[]
  for peer in peers:
   gains=[(peer[m]-own[m])*(1 if m in ('DES','DCS') else -1) for m in MS]
   if all(g>=-1e-12 for g in gains) and any(g>1e-12 for g in gains):dominated.append(peer['candidate'])
  rank.append(dict(window=w,candidate=c,evidence_class='DEV',ranking='Pareto_only_no_weighted_score',dominated_by=';'.join(dominated),on_mean_Pareto_front=not dominated,formal_promotion=False,independence='No verified new embryos/studies'))
  if c.endswith('_D3') and c[:-3] in [x['candidate'] for x in peers]:
   base=c[:-3];pp=[p for p in paired if p['window']==w and p['candidate']==c and p['baseline']==base];v=dict(window=w,candidate=c,matched_baseline=base,status='EXECUTED',evidence_class='DEV',units=len(pp),Pareto_units=sum(z['Pareto'] for z in pp))
   mg=[]
   for m in MS:v['mean_gain_'+m]=mean(pp,'gain_'+m);v['worst_gain_'+m]=min(p['gain_'+m] for p in pp);mg.append(v['mean_gain_'+m])
   v['mean_all_four_improve']=all(g>1e-12 for g in mg);v['decision']='DEV_MATCHED_GAIN' if v['mean_all_four_improve'] and all(v['worst_gain_'+m]>=-1e-12 for m in MS) else 'NO_GO_MATCHED_PARETO';v['formal_promotion']=False
   if w in ('H1','H3'):v['decision']='NO_TEMPORAL_SUPPORT_CLOSURE_ONLY'
   gates.append(v)
 table(R/'evidence/FINAL_MODEL_RANKING.csv',rank);table(R/'evidence/GO_NO_GO.csv',gates)
 stability=[]
 for donor in (0,1,2):
  c='ALPHA_D3' if donor==0 else f'ALPHA_D3_DONOR{donor}';base='ALPHA' if donor==0 else f'ALPHA_DONOR{donor}';pp=[p for p in paired if p['window']=='H2' and p['candidate']==c and p['baseline']==base];assert len(pp)==6
  v=dict(donor_seed=donor,candidate=c,matched_baseline=base,units=6,Pareto_units=sum(p['Pareto'] for p in pp),strict_all_four_units=sum(all(p['gain_'+m]>0 for m in MS) for p in pp),independence='Technical selection/emission seed only; compare actual support overlap')
  for m in MS:v['mean_gain_'+m]=mean(pp,'gain_'+m);v['worst_gain_'+m]=min(p['gain_'+m] for p in pp)
  stability.append(v)
 table(R/'evidence/ALPHA_D3_TECHNICAL_STABILITY.csv',stability)
 gene_groups=collections.defaultdict(list)
 for z in csv.DictReader((R/'evidence/D3_PSEUDOBULK_SHIFT.csv').open()):gene_groups[z['candidate']].append(z)
 tops=[]
 for c,gg in gene_groups.items():
  for rank,z in enumerate(sorted(gg,key=lambda z:abs(float(z['delta'])),reverse=True)[:20],1):tops.append(dict(z,absolute_shift_rank=rank))
 table(R/'evidence/D3_TOP_GENE_SHIFTS.csv',tops)
 lineage=[]
 for p in sorted((R/'predictions').glob('*/*.seal.json')):
  z=json.loads(p.read_text());t=z['trace'];lineage.append(dict(window=z['window'],candidate=z['candidate'],scope=z['evidence_class'],cutoff=z['cutoff'],seed=z['donor_seed'],matrix_SHA=z['prediction_SHA'],packet_SHA=z['packet_SHA'],source_SHA=t.get('source_SHA','see frozen selector or H4 asset binding'),checkpoint_binding=json.dumps(t.get('checkpoint',t.get('checkpoint_SHA',t.get('calibration',{}))),ensure_ascii=False),source_trace=str(p.relative_to(R)),target_used=z['target_used']))
 table(R/'evidence/MODEL_LINEAGE.csv',lineage)
 h2={z['candidate']:z for z in summary if z['window']=='H2'}
 def matched_gain(c):
  base=c[:-3];return all((h2[c][m]-h2[base][m])*(1 if m in ('DES','DCS') else -1)>1e-12 for m in MS)
 best='ALPHA_D3' if matched_gain('ALPHA_D3') else 'ALPHA'
 decision=dict(formal_model='FULL_FORWARD',formal_decision='INSUFFICIENT_EVIDENCE_KEEP_FULL',best_H2_research_candidate=best,best_H4_exploratory='H4_D3_EXPLORATORY',H4_promotion=False,H4_B1_D3='NOT_RUN_NO_H3_INCREMENTAL_DYNAMIC_EVIDENCE',hidden_E12_5_score='UNKNOWN',official_calls=0,receipts=len(rr),executed_score_units=sum(z['status']=='EXECUTED' for z in rr),reused_score_units=sum(z['status']=='REUSED' for z in rr),independent_new_biological_units=0,independence_limit='Reuse developmental datasets; units unknown. 0 verified new independent units is not a claim source had no animals.')
 with (R/'manifests/FINAL_DECISION.json').open('x') as f:json.dump(decision,f,indent=2)
 lines=['# Bioelpis T1 V8 — 最终冲刺实测','',datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),'', '**正式保留：FULL_FORWARD。全部新H4文件为EXPLORATORY，官方提交/评分为0。**','',f'已完成 {len(rr)} 个四指标回执：{decision["executed_score_units"]} 个新增实测、{decision["reused_score_units"]} 个SHA一致复用。没有重跑V7的531个评分。','', '|窗口|候选|DES ↑|DCS ↑|MMD² ↓|CSS ↓|','|---|---|---:|---:|---:|---:|']
 for v in summary:lines.append('|'+v['window']+'|'+v['candidate']+'|'+'|'.join(f'{v[m]:.8f}' for m in MS)+'|')
 lines+=['','各行分别为其名称对应donor seed、S1/S2×eval0/1/2技术均值（未标DONOR的行为donor0）；完整逐格、配对、最坏值、五尺度、上下调命中保留在evidence。没有官方Headline换算。','', '## 十个验收问题','', '1. **D3并非纯协方差收益。** V7定义保留基因方差倍率、rank8协方差传输、零支持/截断和CP10K面板质量投影。drift=0不代表最终均值不变。D3_MECHANISM.csv、D3_STATE_SECOND_ORDER.csv、D3_CLOSURE_DECOMPOSITION.json及两个固定消融逐项量化，不能把所有收益归因于covariance。','']
 for n,c,b in [(2,'ALPHA_D3','ALPHA'),(3,'TRI3_D3','TRI3'),(4,'TOPK_D3','TOPK')]:
  pp=[p for p in paired if p['window']=='H2' and p['candidate']==c and p['baseline']==b];g='，'.join(m+' gain='+format(mean(pp,'gain_'+m),'.8f') for m in MS);lines.append(f'{n}. **{c}相对{b}**：{g}；技术Pareto格 {sum(p["Pareto"] for p in pp)}/6。四项mean全改善={matched_gain(c)}。')
 lines+=['', '5. **H3不能证明D3两天泛化。** 实际重新建立了origin8.5的合法模型；过去官方时点不存在，可靠性全0、方差倍率全1、协方差变换全I。输出与只做数值CP10K闭合的控制逐元素相等；不是方向学习成功。合法外部过去raw虽有存量，但没有可靠相同ontology/基因协方差桥接，均值/方差摘要不能恢复共同basis协方差。没有用9.5/10.5目标补齐。','', '6. **B1_D3未证明互补。** 保留B1同一组选中细胞，D3只能产生闭合舍入。H3的B1与源组成persistence完全相同，11父系rank multiplier全部0；原H3收益不能解释成连续时钟或排序信息。H4_B1_D3因此不生成，不叠加。','', '7. **最强跨时间证据**仍是既有FULL/适用TOPK及谨慎来源组成控制。H2的新增D3组合即便改善，缺少活动二阶更新的两天验证，不具备独立跨跨度升级证据。','', '8. **新的合法H4候选已真实生成回读。** H4_D3_EXPLORATORY与H4_B1_EXPLORATORY均为3000×32285、float32、非负有限、CP10K，矩阵hash和回读一致；FULL/TOPK原件只读链接及来源重建校验保留。详见predictions/H4与H4_CANDIDATE_RISK.csv。','', '9. **H4_D3相对FULL增加的信息**是合法9.5→10.5条件方差/协方差变化的冻结规则外推；H4_B1为明确扩展的来源可实现组成/支持rank规则，未将H2 ALPHA_L1配额移植。两者只能验证来源、结构差异和扰动稳定性，不能验证隐藏12.5得分。H4的11个父系rank multiplier也全部为0；该B1文件实际是来源组成/支持选择对照，相对FULL并未增加可辨识的排序动态。','',f'10. **不足以替换FULL。** H2最佳研究候选：{best}；H4保留H4_D3_EXPLORATORY作为最有明确二阶输入的探索文件。主要风险是发育阶段/跨度迁移、来源状态支持、均值-协方差耦合及缺少独立生物重复。','', '## 机制、工程与复现','', '参数在configs/EXPERIMENT_PROTOCOL.json评分前固定；H4另有生成前协议。H2同一个冻结源侧模型逐选择器建立自己的锚点，没有复制FULL残差。分离selector主效应、D3主效应、交互效应见FACTORIAL_INTERACTIONS.csv；不对技术重复作生物显著性推断。','', 'FULL_NO_COV保留方差倍率但移除rank8传输。FULL_D3_MEAN_CONTROL是32步固定交替约束，降低状态内log均值漂移并保留源零支持/面板线性质量；必须看实测残余均值与二阶变化，不宣称严格均值不变。','', 'H1已实际执行完整短期中性/闭合对照，为同一origin8.5输入；未执行的额外来源敏感性/N搜索明确不计失败。没有下载、架构/温度/随机seed网格。初始checkpoint元数据重复index工程错误已保留原日志并修复；不计科学失败。','', '所有输入输出SHA、源码与日志见manifests/、configs/、src/、logs/。reproduce.sh校验已有交付；冻结资产不覆盖，评价器直接只读复用V7零容差对账版本。']
 lines+=['','## 技术稳定性与二阶消融实测','', '|选择seed|Pareto格/6|ΔDES|ΔDCS|MMD²减少|CSS减少|','|---|---:|---:|---:|---:|---:|']
 for v in stability:lines.append('|'+str(v['donor_seed'])+'|'+str(v['Pareto_units'])+'/6|'+'|'.join(format(v['mean_gain_'+m],'.9f') for m in MS)+'|')
 audits=list(csv.DictReader((R/'evidence/ALPHA_SELECTION_SEED_AUDIT.csv').open()))
 lines+=['','严格四项都改善的技术格数（seed0/1/2）为'+ '/'.join(str(v['strict_all_four_units']) for v in stability)+'，每seed共6格；seed2的DES持平，其余三项改善。选择seed1/2与seed0的细胞重叠数分别为'+', '.join(a['overlap_with_donor0']+'/3000' for a in audits)+'。选中集合有变化，但quota相同、共享来源，不能计作独立胚胎或独立组成预测。','', '|H2固定消融比较|ΔDES|ΔDCS|MMD²减少|CSS减少|','|---|---:|---:|---:|---:|']
 for c,b in [('FULL_D3','FULL'),('FULL_D3','FULL_NO_COV'),('FULL_D3_MEAN_CONTROL','FULL_D3')]:
  gains=[(h2[c][m]-h2[b][m])*(1 if m in ('DES','DCS') else -1) for m in MS]
  lines.append('|'+c+' − '+b+'|'+'|'.join(format(g,'.9f') for g in gains)+'|')
 lines+=['','FULL_D3的pseudobulk漂移L2为0.41967346；去rank8协方差为0.25538813；固定32步均值控制后为0.08905320。前者包含方差、协方差与CP10K非线性闭合的交互；均值控制同时改变二阶统计，所以这是机制消融，不是可完全分离的因果估计。','', 'ALPHA_D3均值变化较大的基因包括Nfia、Opcml、H2afz、Erbb4、Creb5、Tbx18；状态内变化较大的包括NCC-derived、Proepicardium、Epithelium、SV-CM。稀有NCC仅4个锚点，不能把其变化当独立强证据。它们解释预测如何改变，不证明哪一状态造成目标指标收益。全基因与状态表均保留。','', 'H2的所有四指标、配对五个MMD带宽及DE上下调命中均来自冻结评分协议。预测行排序、reference、target统计缓存、PCA、split与eval RNG保持一致。', '', '## 交付与执行证据','', '最佳H2候选真实文件：predictions/H2/ALPHA_D3.h5ad。H4真实文件：predictions/H4/H4_D3_EXPLORATORY.h5ad、H4_B1_EXPLORATORY.h5ad。每个新H5AD的SHA、matrix SHA、回读完整性位于同名.h5ad.json。','', '执行命令与可续跑入口：reproduce.sh resume；完整只读校验：reproduce.sh verify。各实验实际命令和日志见manifests/EXECUTION_COMMANDS.json。ARTIFACT_SHA256_V8.json在数值作业完成及验证后生成，覆盖源码、配置、日志、结果和真实预测。']
 with (R/'MASTER_REPORT_V8.md').open('x') as f:f.write('\n'.join(lines)+'\n')
 with (R/'FINAL_DECISION.md').open('x') as f:f.write('# V8 最终裁定\n\n正式唯一模型：FULL_FORWARD。\n\n最佳H2研究候选：'+best+'。\n\nH4_D3_EXPLORATORY、H4_B1_EXPLORATORY：真实生成的探索候选，未来分数UNKNOWN；不正式晋级。\n\nH3 D3：实际执行，中性/闭合控制，不算两天动态成功。\n\nH4_B1_D3：NOT_RUN，H3未证明独立增量。\n\n额外大规模来源/N/参数搜索：NOT_RUN，按止损不开展。\n\n官方调用/提交：0。隐藏E12.5：未读取。\n')
 print(json.dumps(decision,indent=2),flush=True)
if __name__=='__main__':main()
