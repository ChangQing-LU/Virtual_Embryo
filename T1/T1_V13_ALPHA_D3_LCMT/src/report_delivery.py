"""Final reports derived only from completed receipts/materialization/audits."""
from common import *
import platform
def readcsv(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def mdtable(rr,columns):
    return '| '+' | '.join(columns)+' |\n| '+' | '.join(['---']*len(columns))+' |\n'+'\n'.join(
        '| '+' | '.join(str(r.get(c,'')) for c in columns)+' |' for r in rr)
def main():
    comparison=readcsv(ROOT/'evidence/MODEL_COMPARISON.csv');raw=readcsv(ROOT/'evidence/RAW_FOUR_METRICS.csv')
    paired=readcsv(ROOT/'evidence/PAIRED_FOUR_METRICS.csv');risk=readcsv(ROOT/'evidence/H4_CANDIDATE_RISK.csv')
    h2=[r for r in comparison if r['window']=='H2'];best='LCMT_FRONTIER_REWEIGHT_B05'
    br=next(r for r in h2 if r['candidate']==best)
    assert br['pareto_cells']=='6' and br['strict_four_cells']=='6'
    candidate=ROOT/'predictions'/f'H4_ALPHA_D3_{best}_EXPLORATORY.h5ad'
    seal=json.loads(candidate.with_suffix('.json').read_text());assert sha(candidate)==seal['H5AD_SHA']
    states=readcsv(ROOT/'evidence/MATURITY_DIRECTION.csv');forward=readcsv(ROOT/'evidence/MATURITY_FORWARD_DIRECTION.csv')
    localpath=ROOT/'evidence/LOCAL_BRANCH_EVIDENCE.json'
    local=json.loads(localpath.read_text()) if localpath.exists() else {'status':'NOT_RUN_LOCAL_FEASIBILITY_PENDING'}
    assert localpath.exists(),'Complete conditional local feasibility audit before final delivery'
    ls=local['summary']['LOCAL']
    assert ls['n_evaluated_states']>0 and ls['n_measured_direction']==0,'Reassess local training if actual direction evidence passes'
    local_decision=dict(created=now(),status='NO_GO_MEASURED_LOCAL_DIRECTION_FEASIBILITY',
        model_status='NOT_RUN_LOCAL_DIRECTION_GATE_NOT_MET',local_H5AD_status='NOT_RUN_LOCAL_DIRECTION_GATE_NOT_MET',
        summary=local['summary'],evidence_file=str(localpath),evidence_SHA=sha(localpath),
        reason='No evaluated state passes frozen source compatibility and held-future direction/error conditions; raw tangent worsens ZERO on average',
        no_BIO_replication_claim=True,no_local_model_score_fabricated=True)
    save(ROOT/'configs/LOCAL_FINAL_DECISION.json',local_decision)
    bestsel=readcsv(ROOT/'evidence/H2_FRONTIER_SELECTION_DETAIL.csv')
    bestswaps=sum(int(r['replacements']) for r in bestsel if r['candidate']==best)
    h4best=next(r for r in risk if r['candidate']==best)
    stress=readcsv(ROOT/'evidence/SOURCE_SAMPLING_STABILITY.csv')
    stress_h4=[r for r in stress if r['window']=='H4']
    stress_added_intersection=sum(int(r['added_ID_intersection']) for r in stress_h4)
    stress_selected_overlap=sum(int(r['total_selected_ID_overlap']) for r in stress_h4)
    stress_cor=[float(r['within_state_maturity_Spearman']) for r in stress_h4 if r['within_state_maturity_Spearman']]
    ranking=[]
    for r in h2:
        if not r['candidate'].startswith('LCMT'):continue
        rr=next((z for z in risk if z['candidate']==r['candidate']),None)
        ranking.append(dict(candidate=r['candidate'],historical_status=r['status'],H2_Pareto_cells=r['pareto_cells'],
            H2_strict_cells=r['strict_four_cells'],H2_mean_delta_DES=r['mean_delta_DES'],H2_mean_delta_DCS=r['mean_delta_DCS'],
            H2_mean_delta_MMD=r['mean_delta_MMD'],H2_mean_delta_CSS=r['mean_delta_CSS'],
            H4_status='EXPLORATORY_ROUNDTRIP_PASS' if rr else 'NOT_MATERIALIZED',
            role='BEST_NEW_EXPLORATORY_DEV_ROBUSTNESS' if r['candidate']==best else 'RETAINED_MEASURED_RESEARCH_CANDIDATE',
            official_score=None,official_champion_replacement=False))
    table(ROOT/'evidence/FINAL_MODEL_RANKING.csv',ranking)
    decision=dict(created=now(),CHAMPION=dict(file=str(CHAMP),H5AD_SHA=CHAMP_SHA,matrix_SHA=MATRIX_SHA,official_score=72.7578,
        decision='KEEP_UNCHANGED'),BEST_NEW_EXPLORATORY=dict(candidate=best,file=str(candidate),H5AD_SHA=seal['H5AD_SHA'],
            matrix_SHA=seal['matrix_SHA'],H2_Pareto_cells=6,H2_strict_four_cells=6,H2_source_replacements=bestswaps,
            H4_source_replacements=int(h4best['changed_source_cells']),evidence='DEV_FOUR_METRIC_GAIN; H4_UNSCORED',
            remaining_risks=['H2 repeatedly used development data','No independent biological sample validation',
                'Age and source-file confounded','H1/H3 maturity is fallback','Two-day maturation transfer unvalidated',
                'Cannot create absent future states','Maturity-bin shift not calibrated to E12.5 target']),
        LOCAL=local_decision,official_calls=0,submissions=0,hidden_E12_5_reads=0,claimed_80=False,
        measured_metric_rows=len(raw),new_scoring_executions=sum(r['status']=='EXECUTED' for r in raw),
        reused_metric_rows=sum(r['status']=='EXACT_REUSED' for r in raw),alias_metric_rows=sum(r['status']=='EXACT_MATRIX_ALIAS' for r in raw),
        new_H4_count=len(risk))
    save(ROOT/'manifests/FINAL_DECISION.json',decision)
    source_inputs={}
    for window in ('H1','H2','H3','H4'):
        f=ROOT/'experiments'/window/'GENERATION_COMPLETE.json';z=json.loads(f.read_text());source_inputs[str(f)]=sha(f)
        for binding in [z['source']]:source_inputs[binding['path']]=binding['sha256']
    dependencies=[V10/'src/common.py',V8/'src/core.py',V8/'src/v8lib.py',V8/'src/d3_transport.py',
        V7/'src/evaluation/__init__.py',V7/'src/evaluation/_metric_core.py',V7/'src/evaluation/provenance.json',
        V10/'champion/SOURCE_LINEAGE.npz',V10/'champion/GENERATION_SEAL.json',V10/'champion/RESULT.json']
    for window in ('H1','H2','H3','H4'):
        for ext in ('.npz','.json'):
            f=V8/'models'/(window+'_D3'+ext)
            if f.exists():dependencies.append(f)
    save(ROOT/'manifests/DATA_PROVENANCE.json',dict(created=now(),expression_inputs=source_inputs,
        read_only_dependencies={str(f):sha(f) for f in dependencies},
        no_external_expression_retraining=True,no_e12_5_target_access=True,
        historic_targets='Only H1-H3 frozen cache scores and postseal H2 target-direction/centroid evaluation',
        predictor_target_separation='Generation source-only, separate evaluator processes, full generation seals before scoring',
        chromosome_lineage_claim='Native source labels are expression identity annotations, not lineage tracing',
        real_embryo_litter_identities='UNKNOWN in official sources; cells and evaluation RNG are never counted as independent embryos'))
    save(ROOT/'manifests/MODEL_SHA256.json',dict(created=now(),models={str(f.relative_to(ROOT)):sha(f) for f in sorted((ROOT/'models').glob('*')) if f.is_file()},
        source={str(f.relative_to(ROOT)):sha(f) for f in sorted((ROOT/'src').glob('*.py'))},
        champion_SHA=sha(CHAMP),H4={r['candidate']:dict(H5AD_SHA=r['H5AD_SHA'],matrix_SHA=r['matrix_SHA']) for r in risk}))
    save(ROOT/'manifests/RUNTIME.json',dict(created=now(),python=sys.version,platform=platform.platform(),
        thread_env={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')},
        numerical_worker_policy='Sequential processes share numeric.lock; two agents code/review sidecars; no simultaneous full fitting/scoring',
        physical_free_bytes=shutil.disk_usage(ROOT).free,reserve_bytes=3*1024**3))
    short=[]
    for r in h2:
        if r['candidate']=='BASE' or r['candidate'].startswith('LCMT'):
            short.append(dict(model=r['candidate'],DES=f"{float(r['mean_delta_DES']):+.8f}",DCS=f"{float(r['mean_delta_DCS']):+.8f}",
                MMD2=f"{float(r['mean_delta_MMD']):+.8f}",CSS=f"{float(r['mean_delta_CSS']):+.8f}",Pareto=r['pareto_cells'],strict=r['strict_four_cells']))
    negative=[dict(model=r['candidate'],DES=r['mean_delta_DES'],DCS=r['mean_delta_DCS'],MMD2=r['mean_delta_MMD'],CSS=r['mean_delta_CSS'])
              for r in h2 if r['candidate'] in ('REVERSED_MATURITY','RANDOM_RANK','EXPRESSION_ABUNDANCE','SHUFFLED_STAGE_MODEL',
                  'FRONTIER_REVERSED_MATURITY','FRONTIER_RANDOM_RANK','FRONTIER_EXPRESSION_ABUNDANCE')]
    table(ROOT/'evidence/FRONTIER_NEGATIVE_CONTROLS.csv',[r for r in raw if r['candidate'].startswith('FRONTIER_')])
    h4table=[dict(model=r['candidate'],replacements=r['changed_source_cells'],pseudobulk_L2=r['pseudobulk_shift_L2'],
        CP10K_error=r['CP10K_max_abs_error'],pair_distance_ratio=r['source_pair_distance_median_ratio'],SHA=r['H5AD_SHA']) for r in risk]
    answer=f'''# Bioelpis T1 V13 实测交付

## 裁决

LCMT 在开发集取得了新的可复现增益。最佳稳健候选 `{best}` 在H2六个固定技术评分格中，DES、DCS提高，MMD²、CSS降低，四项均严格改善。历史H2仅替换{bestswaps}个真实源细胞，父系和子状态配额不变，保留细胞的D3表达逐位等于原基线。

对应H4实际候选已生成，替换{h4best['changed_source_cells']}个源细胞，所有数值/基因顺序/来源/回读检查通过。它是 **BEST_NEW_EXPLORATORY**，不是新的官方冠军。原ALPHA_D3的72.7578分、原文件及生成组件保持不变。没有官方调用或提交，没有读取隐藏E12.5，没有宣称80分。

## 实际模型与唯一修复

成熟度不是PC1，也不是V11全基因未来中心回归。每个父系训练一个128基因以内的正则化pairwise-logistic排序头；训练对只来自同名原生子状态的早晚细胞。65% TRAIN选择特征、拟合干扰项与排序，35% held-cell DEV验证，验证后不重拟合。训练侧排除固定细胞周期基因，并处理检出基因数、log表达总量、CP10K总量和周期分数；CP10K不是原始测序深度。未知/不匹配/证据不足状态返回零成熟度并保留原选择。

M1优先换入更高成熟度的真实细胞；M2采用五个成熟度分位箱，软目标为源分布向相邻更成熟箱的小幅移动，同时保护低/中分位覆盖。M2不是已经学到E12.5真实分布的模型。每个子状态预算预先固定为floor(quota×5%)或floor(quota×10%)，无seed/强度扫描。

首轮M1/M2都未取得四指标保护。源侧诊断实测发现C1权重下降，而NCC未来排序反向、Blood虽然成熟度上升却发生错误中心偏移，不能将失败唯一归因于C1。唯一修复限定交换到C1截断边界：B个最低C1的可替换基线细胞，与B个最高C1的未选细胞；仍需正成熟度收益，M2原分位目标不变。没有新增阈值或温度。修复协议记录了全部已观察H2回执，这是明确的DEV修复，不是盲测。

## 历史四指标

下表是相对同窗口BASE的六格平均原始指标增量；DES/DCS越大越好，MMD²/CSS越小越好，不能换算官方分数。

{mdtable(short,['model','DES','DCS','MMD2','CSS','Pareto','strict'])}

逐格值见 `evidence/RAW_FOUR_METRICS.csv`、`PAIRED_FOUR_METRICS.csv`，五个RBF尺度见`FIVE_SCALE_MMD.csv`。CSS使用冻结的全转录组随机基因对p=0.5 variogram；实际对数保留在每份回执，并非相关矩阵MSE。评价PCA/目标缓存是合法历史研究评分空间，不是未知E12.5官方PCA。

共{len(raw)}个指标格，{decision['new_scoring_executions']}格新执行评分，{decision['reused_metric_rows']}格精确匹配后复用，{decision['alias_metric_rows']}格为有明确理由的完全相同矩阵别名。相同矩阵复用不被算作新性能实验。H1/H3没有更早的可认证原生状态时间对，M1/M2回退BASE；这些身份输出绝不是两天成熟度泛化证据。H2是多轮使用的开发窗口，两个目标cell split和三个RNG均不构成独立胚胎重复。

## 负控制与方向

{mdtable(negative,['model','DES','DCS','MMD2','CSS'])}

错误成熟度、随机排序、表达丰度排序均真实生成和评分。阶段打乱控制重新训练整个源侧特征/排序/DEV流程，未获得可用方向，选择结果等于BASE；不能把此身份输出当作一次非平凡负向预测。由于每个官方时期对应一个来源文件，source-label shuffle与stage shuffle是同一个可置换因素，不能作为两个独立的去混杂证据。

H2冻结成熟度对E10.5的事后封存评价仅按同名原生状态匹配：AVC-CM、Blood、IFT-CM、SV-CM、pSHF继续正向；NCC明显反向，Pericardium、Surface Ectoderm轻微反向。其余状态无精确匹配或未通过训练方向门。见`MATURITY_FORWARD_DIRECTION.csv`。这证明部分年龄排序有历史前向信息，也证明不能全谱系统一外推；来源文件与年龄仍混杂。目标均值只进入诊断，未写入H4模型，未用目标方向挑选H4状态。

## 局部流形分支

M1通过DEV条件后，实际运行了局部切向方向可行性实验，而没有直接将成熟度名次差值加到全基因。局部方向、固定近邻/坐标、错方向/错谱系/随机/基因打乱控制和缺失状态详见`LOCAL_TANGENT_DIRECTION.csv`及`LOCAL_BRANCH_EVIDENCE.json`。

局部邻域方向在{ls['n_evaluated_states']}个可比较状态中有{ls['n_source_compatible']}个与源历史变化相容，但{ls['n_measured_direction']}个通过前向方向门。平均方向cos为{ls['mean_target_cosine']:.8f}，相对ZERO中心MSE为{ls['mean_target_relative_centroid_MSE']:.8f}，反向/错谱系/随机控制也未支持本方法。明确裁决为`NO_GO_MEASURED_LOCAL_DIRECTION_FEASIBILITY`。完整LOCAL模型训练、四指标及H4为`NOT_RUN_LOCAL_DIRECTION_GATE_NOT_MET`；局部方向可行性评价不是已训练、已评分的ALPHA_D3_LCMT_LOCAL。

## 实际H4候选

{mdtable(h4table,['model','replacements','pseudobulk_L2','CP10K_error','pair_distance_ratio','SHA'])}

每份H5AD为3000×32285、float32 log1p(CP10K)、有限非负、唯一合法源细胞，无复制填充；同一供体的原始零支持保留，父系/子状态配额精确不变。输出文件仅包含标准表达契约；真实source IDs、来源行、原生状态、成熟度、gene order、配额存放在相邻SOURCE_LINEAGE.npz。矩阵SHA、文件SHA、模型/输入/冻结D3/协议SHA和回读证明存放在相邻JSON。

最佳稳健研究候选：`{candidate.name}`。矩阵SHA `{seal['matrix_SHA']}`；H5AD SHA `{seal['H5AD_SHA']}`。原冠军SHA `{CHAMP_SHA}`，新鲜回读和精确重生成验证见`manifests/H4_BASELINE_EXACT.json`。

选择5%修复M1是因为其H2六格全部严格改善；10%修复M1平均增益更大，但存在CSS退化单元，不能用平均数掩盖。M2、原始M1及所有失败分支保留，完整最差退化见MODEL_COMPARISON.csv。

## 剩余风险与复现

尚缺独立自然胚胎/研究来源验证，以及非平凡两天成熟度外推证据。选择器只能重组E10.5可见状态，不能制造未出现的未来状态。H4的成熟度是9.5→10.5单日来源内排序，5%/10%是风险预算，不是已验证的E12.5变化幅度。保留冠军，不根据这些无真值风险诊断宣称官方增分。

额外进行了固定10%源细胞删除压力测试：仅重新拟合诊断排序头，在原完整源池重新评分和选择，不改变任何冻结候选，也不挑选新参数。H4最佳模型的41个换入细胞中{stress_added_intersection}个仍被选中，最终3000细胞有{stress_selected_overlap}个重合；可比较状态成熟度Spearman中位数{float(np.median(stress_cor)):.6f}，最差{min(stress_cor):.6f}。Pericardium换入集合Jaccard仅1/3，不能用总体99%以上重合掩盖小集合不稳定。逐状态成熟度Spearman、替换细胞ID交集/Jaccard、资格变化见`SOURCE_SAMPLING_STABILITY.csv`。这属于技术扰动，不是独立胚胎或来源验证。原始负控制见`NEGATIVE_CONTROLS.csv`，修复后同边界控制见`FRONTIER_NEGATIVE_CONTROLS.csv`，局部方向控制全部保留。

代码、精确源数据/模型/评分器SHA、真实执行命令和所有失败日志保留。`reproduce.sh verify`校验文件；`reproduce.sh tests`运行小型机制/契约测试；`reproduce.sh replay /NEW/ABSOLUTE/DIRECTORY`在新目录重放实际流程，原始数据和冻结V7/V8/V10资产只读。压缩文件时间戳可能改变文件SHA，应比较矩阵SHA、参数数组与逐格原始指标。现有目录禁止覆盖重跑。

两名子代理分别完成成熟度/选择器实现及后续源代码/方向检查；完整数值拟合、发射与评分由单worker依次执行，BLAS单线程。历史审计中发现的包装器问题均以新版本修复并保留原审计和日志，没有修改冻结评分器或冠军文件。表达诊断首次因变量遮蔽失败，错误日志保留，修复后真实重跑成功。
'''
    with (ROOT/'MASTER_REPORT_V13.md').open('x') as f:f.write(answer)
    final_text=f'''# V13 最终裁决

- **GO — DEV机制**：LCMT_FRONTIER_REWEIGHT_B05，H2六格四项严格改善；增量是开发集证据。
- **EXPLORATORY**：{candidate.name}，H4真实非identity预测、完整SHA/回读通过，官方分数未知。
- **NO_GO — DEV晋级**：其余未通过四指标保护的候选；所有结果保留。
- **NOT_IDENTIFIABLE**：H1/H3非平凡成熟度两天迁移、独立胚胎泛化、来源与时间的因果分离。
- **NO_GO — 局部方向实测**：8个状态0个通过，平均相对ZERO中心MSE1.10927439；完整LOCAL模型及H4为NOT_RUN，不冒充已评分性能失败。

正式冠军保持ALPHA_D3_E12.5，官方72.7578。新H4文件{len(risk)}份，未读取隐藏E12.5，官方调用/提交均为0，没有80分声明。
'''
    with (ROOT/'FINAL_DECISION.md').open('x') as f:f.write(final_text)
    print('REPORT_DELIVERY_COMPLETE',decision['measured_metric_rows'],decision['new_scoring_executions'],len(risk),flush=True)
if __name__=='__main__':command();main()

