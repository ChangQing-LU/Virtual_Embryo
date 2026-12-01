"""Report eight metrics, four score groups, exact paired ablations and conservative gates."""
import csv
import json
from collections import defaultdict
from statistics import mean

METRICS = ['de_score', 'de_direction', 'mmd_u', 'variogram', 'd2_shape', 'occupancy_dice', 'scale_log_ratio', 'neighborhood_mmd']
GROUPS = {'change': {'de_score': .5, 'de_direction': .5}, 'state': {'mmd_u': .6, 'variogram': .4},
          'shape': {'d2_shape': 1/3, 'occupancy_dice': 1/3, 'scale_log_ratio': 1/3},
          'niche': {'neighborhood_mmd': 1}}


def read(path):
    return json.loads(path.read_text())


def avg(values):
    values = list(values)
    return mean(values) if values and all(v is not None for v in values) else None


def delta(a, b):
    return None if a is None or b is None else a - b


def fmt(value, places=4):
    return 'NA' if value is None else f'{value:.{places}f}'


def report(root):
    plan = read(root / 'PLAN.json')
    rows, pairs, decisions, means = [], {}, {}, {}
    keys = ['local_score', 'published_score', 'gate_score', *GROUPS, 'gate_shape', *METRICS]
    for phase in ('screen', 'confirm'):
        for fold in plan['folds']:
            complete = read(root / 'generation' / fold / 'GENERATE_COMPLETE.json')
            qc = {(q['method'], q['seed']): q['qc'] for q in complete['predictions']}
            scores = read(root / 'evaluation' / phase / fold / 'SUMMARY.json')['rows']
            baselines = {q['prediction']['generation_seed']: q for q in scores if q['prediction']['method'] == 'raw_pca240'}
            current = {}
            for item in scores:
                method, seed = item['prediction']['method'], item['prediction']['generation_seed']
                skills = item['local_anchors']['skills']
                invalid = item['local_anchors']['invalid_anchor_metrics']
                group_values = {g: (None if invalid else 25 * sum(w * skills[m] for m, w in weights.items()))
                                for g, weights in GROUPS.items()}
                same_shape = qc[method, seed]['coordinate_multiset_sha256'] == qc['raw_pca240', seed]['coordinate_multiset_sha256']
                raw_baseline = baselines[seed]
                baseline_shape = (None if raw_baseline['local_anchors']['invalid_anchor_metrics'] else
                                  25 * sum(raw_baseline['local_anchors']['skills'][m] / 3 for m in GROUPS['shape']))
                gate_shape = baseline_shape if same_shape else group_values['shape']
                gate_score = (None if any(v is None for v in [*group_values.values(), gate_shape]) else
                              group_values['change'] + group_values['state'] + group_values['niche'] + gate_shape)
                row = {'phase': phase, 'fold': fold, 'method': method, 'output_seed': seed,
                       'local_score': item['local_formula_score'], 'published_score': item['published_anchor_score'],
                       'gate_score': gate_score, **group_values, 'gate_shape': gate_shape,
                       'same_coordinate_multiset_as_pca': same_shape, 'prediction_sha256': item['prediction']['sha256'],
                       'invalid_local': ','.join(invalid),
                       'invalid_published': ','.join(item['published_anchor_details']['invalid_anchor_metrics']),
                       **{m: item['raw'][m] for m in METRICS}}
                rows.append(row)
                current[method, seed] = row
            case = phase + '/' + fold
            groups = defaultdict(list)
            for (method, seed), row in current.items():
                groups[method].append(row)
            means[case] = {method: {k: avg(v[k] for v in values) for k in keys} for method, values in groups.items()}
            pairs[case] = {}
            for variant in ('spatial', 'expression', 'geometry', 'full'):
                comparisons = defaultdict(list)
                for t in plan['training_seeds']:
                    controls = {'pca240': 'raw_pca240', 'expression_jepa': f'jepa_official_long_t{t}',
                                'matched_direct': f'direct_{variant}_t{t}', 'spatial_only': f'jepa_spatial_t{t}',
                                'pool_uniform': 'pool_uniform_pca240'}
                    if variant in ('spatial', 'full'):
                        controls['shuffled_graph'] = f'shuffled_{variant}_t{t}'
                    for seed in plan['output_seeds']:
                        a = current[f'jepa_{variant}_t{t}', seed]
                        for control, name in controls.items():
                            b = current[name, seed]
                            comparisons[control].append({'training_seed': t, 'output_seed': seed,
                                                        **{k: delta(a[k], b[k]) for k in keys}})
                pairs[case][variant] = {c: {'values': values, 'means': {k: avg(v[k] for v in values) for k in keys}}
                                        for c, values in comparisons.items()}
    for fold in plan['folds']:
        decisions[fold] = {}
        for variant in ('spatial', 'expression', 'geometry', 'full'):
            reasons = []
            for phase in ('screen', 'confirm'):
                p = pairs[phase + '/' + fold][variant]
                for control in ('pca240', 'expression_jepa', 'matched_direct'):
                    comparison = p[control]
                    if comparison['means']['gate_score'] is None:
                        reasons.append(f'{phase}/{control}: unavailable score')
                    elif any(v['gate_score'] <= 0 for v in comparison['values']):
                        reasons.append(f'{phase}/{control}: not every paired total improves')
                    for group in ('change', 'state', 'gate_shape', 'niche'):
                        v = comparison['means'][group]
                        if v is None or v < -1e-9:
                            reasons.append(f'{phase}/{control}: mean {group} regression')
            decisions[fold][variant] = {'status': 'not_promoted' if reasons else 'screen_pass_requires_seed73_confirmation',
                                        'reasons': reasons}
    out = root / 'report'
    with (out / 'METRICS.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out / 'RESULTS.json').open('x') as f:
        json.dump({'predictions': sum(len(read(root/'generation'/fold/'GENERATE_COMPLETE.json')['predictions']) for fold in plan['folds']),
                   'scores': len(rows), 'means': means, 'comparisons': pairs, 'decisions': decisions}, f, ensure_ascii=False, indent=2, allow_nan=False)
    text = ['# 三维图 JEPA 与四类目标实验', '',
            '两组训练种子、两组输出种子、两套冻结评分抽样；同一官方来源与面板，不加入新外部数据。',
            '骨干以连续三维块遮蔽预训练，随后冻结骨干，拟合表达/状态质量、三维形变和尺度输出。',
            'JEPA 时间预测器以另一合法来源阶段的冻结空间编码器表征为目标作集合预测；读出使用预测未来 latent。direct 同时移除 EMA 及时间 latent JEPA 损失。',
            'direct 是同结构、同预算的掩码 PCA 直接预测；shuffled 使用打乱邻接图。',
            '表达头直接从真实来源表达预测目标，替代原始 O037 表达配方；未把未来残差再次叠加到 O037。', '',
            '| 抽样/任务 | JEPA 模块 | 总分 Δ vs PCA | 总分 Δ vs 原表达 JEPA | 总分 Δ vs 同结构 direct | 表达变化 Δ vs PCA | 状态 Δ | 形态 Δ | 邻域 Δ |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for case, variants in pairs.items():
        for variant, c in variants.items():
            p = c['pca240']['means']
            text.append(f'| {case} | {variant} | {fmt(p["gate_score"])} | {fmt(c["expression_jepa"]["means"]["gate_score"])} | '
                        f'{fmt(c["matched_direct"]["means"]["gate_score"])} | {fmt(p["change"])} | {fmt(p["state"])} | '
                        f'{fmt(p["gate_shape"])} | {fmt(p["niche"])} |')
    text += ['', '表内总分用于门槛：坐标点集与 PCA 完全相同的候选，共用配对 PCA 的几何三项以排除行序子抽样差异；真实改变点云的候选保留其真实几何分。原始总分在 CSV 中完整保留。',
             '每类分组分值占总分 25 分；group delta 正值为改善。NFS 原始值越低越好。', '',
             '| 任务 | 模块 | 状态 |', '| --- | --- | --- |']
    for fold, variants in decisions.items():
        for variant, decision in variants.items():
            text.append(f'| {fold} | {variant} | {decision["status"]} |')
    text += ['', '门槛：两套抽样中，相对 PCA240、匹配种子的表达 JEPA 和同模块 direct，每个训练/输出种子的总分均须改善，四类平均分不下降；本轮采用零退步容忍。通过者需预设第三种子 73 确认，不能直接认定晋级。',
             '', '## 全部原始方法均值', '', '| 抽样/任务 | 方法 | 本地分 | 公开锚点离线分 | 门槛用分 | NFS ↓ |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    for case, methods in means.items():
        for method, values in methods.items():
            text.append(f'| {case} | {method} | {fmt(values["local_score"])} | {fmt(values["published_score"])} | '
                        f'{fmt(values["gate_score"])} | {fmt(values["neighborhood_mmd"],6)} |')
    text += ['', '## 范围与限制', '',
             '- 同阶段空间预训练采用空间块及缓冲区；冻结骨干后的全器官任务头采用随机不重叠细胞池。二者不是独立胚胎重复。',
             '- 每折仅使用同上一轮的两个官方端点。跨阶段任务训练采用正/反方向集合监督，不使用逐细胞对应，也未加入新的 EMA/OMIX 数据。',
             '- 组成读出限制在两个冻结基线供体集合的并集内，无放回加权选取；另评分同池均匀选取对照。此供体支持边界限制了组成变化能力。',
             '- 任务损失在小批量集合上近似；NFS 训练为软邻域，最终评分为冻结硬邻域算法。状态质量的训练近似与离散无放回选取存在差异。',
             '- 软占据损失使用合法来源的共同对齐帧和软体素，真实评分仍按原始规范计算；不是对评分器的替换。',
             '- 本轮为分阶段冻结骨干的可执行试验，尚非全部参数端到端训练的大规模三维时空基础模型。',
             '- 所有验证目标在预测冻结后打开。没有官方隐藏 E7.75/E12.5 新返分，也没有比赛上传。']
    (out / 'REPORT.md').write_text('\n'.join(text) + '\n')
