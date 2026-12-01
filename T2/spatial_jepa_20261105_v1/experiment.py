"""Same-stage graph pretraining, source-stage transition fitting, paired T2 readouts."""
from copy import deepcopy
from pathlib import Path
import json
import time
import shutil

import anndata as ad
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
import torch

from embryo_jepa.artifacts import sha, array_sha, write_json
from embryo_jepa.data import Reader, input_manifest
from embryo_jepa.baselines import save
from embryo_jepa.models import feature_diagnostics
from embryo_jepa.spatial import frame, raw_pca_features
from embryo_jepa.release_t2 import damped_horizon
from embryo_jepa._vendor.matching import neighbors as spatial_neighbors, normalized_cost, assign_coordinates

from graph_model import GraphEncoder, TransitionHeads, neighbors, geometry_basis, fit_graph, encode_full
from objectives import groups, normalize_cloud, mmd


def read(path):
    return json.loads(Path(path).read_text())


def tensor(value):
    return torch.as_tensor(np.asarray(value), dtype=torch.float32)


def prepare(root, plan, fold):
    config = read(root / f'configs/{fold}.json')
    run = root / 'generation' / fold
    run.mkdir()
    manifest = input_manifest(config, plan['data_root'])
    write_json(run / 'INPUTS.json', manifest)
    reader = Reader(manifest, set(config['inputs']), run / 'generation_access.jsonl')
    pops = [reader.read(role) for role in config['inputs']]
    positions, _, frame_info = frame(*pops, 1, 30)
    rng = np.random.default_rng(plan['cohort_seed'])
    stages, identities, pooled = [], [], []
    for pop, u, age in zip(pops, positions, config['times']):
        x = pop.X.toarray().astype(np.float32)
        centered = pop.C - pop.C.mean(0)
        rms = np.sqrt(np.mean(np.sum(centered**2, axis=1)))
        axis = np.linalg.eigh(u.T @ u)[1][:, -1]
        projection = u @ axis
        low, high = np.quantile(projection, [0.70, 0.80])
        space_pool, diagnostic_pool = np.flatnonzero(projection <= low), np.flatnonzero(projection >= high)
        space_rows = rng.choice(space_pool, min(plan['cohort_per_stage'], len(space_pool)), replace=False)
        space_diag = rng.choice(diagnostic_pool, min(512, len(diagnostic_pool)), replace=False)
        # Whole-organ task loss needs a representative organ, separate from the spatial pretext split.
        order = rng.permutation(len(x))
        task_diag = order[:512]
        task_rows = order[512:512 + plan['cohort_per_stage']]
        ids = neighbors(u, 60)
        stage = {'x': x, 'u': u.astype(np.float32), 'rms': float(rms), 'age': float(age),
                 'space_train': space_rows, 'space_diag': space_diag, 'task_train': task_rows,
                 'task_diag': task_diag, 'basis': geometry_basis(u, ids)}
        stages.append(stage)
        pooled.append(x[space_rows])
        identities.append({'source_sha256': pop.source_sha, 'age': age, 'rms': rms,
                           'space_train': pop.rows[space_rows].tolist(), 'space_diag': pop.rows[space_diag].tolist(),
                           'task_train': pop.rows[task_rows].tolist(), 'task_diag': pop.rows[task_diag].tolist(),
                           'split': 'spatial pretext: lower 70% vs upper 20%, 10% buffer; frozen-backbone task heads: random disjoint whole-organ cell pools; not biological replication'})
    pooled = np.concatenate(pooled)
    mean, scale = pooled.mean(0), np.maximum(pooled.std(0), 0.1)
    pca = PCA(n_components=64, svd_solver='randomized', random_state=plan['cohort_seed']).fit((pooled - mean) / scale)
    pca_scale = np.maximum(np.sqrt(pca.explained_variance_), 0.1).astype(np.float32)
    basis = (pca.components_[:32] * pca_scale[:32, None] * scale[None]).astype(np.float32)
    raw_pca = (pca.components_[:30] / scale[None]).astype(np.float32)
    probes = ((pooled[:1024] - mean) @ raw_pca.T).astype(np.float32)
    bandwidth = float(np.median(np.sum((probes[:512] - probes[512:1024])**2, axis=1)))
    transform = {'mean': mean, 'scale': scale, 'pca': pca.components_.astype(np.float32), 'pca_scale': pca_scale,
                 'program_basis': basis, 'raw_pca': raw_pca, 'bandwidth': max(bandwidth, 1),
                 'span': float(np.diff(config['times'])[0])}
    np.savez_compressed(run / 'TRANSFORM.npz', **transform)
    write_json(run / 'COHORT.json', {'stages': identities, 'source_only_pca_sha256': array_sha(pooled), 'frame': frame_info})
    return config, run, pops, stages, transform


def group_arguments(transform, seed):
    rng = np.random.default_rng(seed)
    g = len(transform['mean'])
    i = rng.integers(0, g, 512)
    j = (i + rng.integers(1, g, 512)) % g
    axis = torch.linspace(-2.8, 2.8, 10)
    grid = torch.cartesian_prod(axis, axis, axis)
    return {'pca': tensor(transform['raw_pca']), 'mean': tensor(transform['mean']),
            'bandwidth': transform['bandwidth'], 'pairs': (torch.from_numpy(i), torch.from_numpy(j)), 'grid': grid}


def task_batch(stage, features, rows):
    return {'h': tensor(features[rows]), 'global_h': tensor(features[stage['task_train']].mean(0))[None],
            'x': tensor(stage['x'][rows]), 'u': tensor(stage['u'][rows]), 'basis': tensor(stage['basis'][rows]),
            'age': stage['age'], 'log_rms': float(np.log(stage['rms'])), 'rms': stage['rms']}


def fit_heads(stages, features, transform, seed, variant, steps, batch_size, temporal_jepa=True):
    torch.manual_seed(seed + 310)
    rng = np.random.default_rng(seed + 311)
    model = TransitionHeads(transform['program_basis'], transform['span'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    expression, geometry = variant != 'geometry', variant != 'expression'
    arguments = group_arguments(transform, seed + 312)
    reference = [tensor(s['x'][s['task_train']].mean(0)) for s in stages]
    # Loss units fixed using legal source-to-source copy predictions, not validation targets.
    normalizers = []
    with torch.no_grad():
        for a, b in ((0, 1), (1, 0)):
            ar = rng.choice(stages[a]['task_train'], batch_size, replace=False)
            br = rng.choice(stages[b]['task_train'], batch_size, replace=False)
            normalizers.append(groups(tensor(stages[a]['x'][ar]), tensor(stages[a]['u'][ar] * stages[a]['rms']),
                                      tensor(stages[b]['x'][br]), tensor(stages[b]['u'][br] * stages[b]['rms']),
                                      reference[a], torch.full((batch_size,), 1 / batch_size), **arguments).abs())
    normalizer = torch.maximum(torch.stack(normalizers).mean(0), torch.tensor([0.03, 0.005, 0.03, 0.005]))
    history = []
    for step in range(steps):
        a, b = ((0, 1) if step % 2 == 0 else (1, 0))
        s, target = stages[a], stages[b]
        ar = rng.choice(s['task_train'], batch_size, replace=False)
        br = rng.choice(target['task_train'], batch_size, replace=False)
        batch = task_batch(s, features[a], ar)
        prediction = model(batch['h'], batch['global_h'], s['age'], target['age'], batch['log_rms'],
                           batch['basis'], batch['x'], expression, geometry)
        mass = prediction['logits'].softmax(0)
        if geometry:
            shape, _ = normalize_cloud(batch['u'] + prediction['displacement'])
            radius = s['rms'] * torch.exp(prediction['growth'].mean())
            c = shape * radius
        else:
            c = batch['u'] * s['rms']
        values = groups(prediction['x'], c, tensor(target['x'][br]), tensor(target['u'][br] * target['rms']),
                        reference[a], mass, **arguments)
        # All four families remain present. Off-head families can still diagnose tradeoffs.
        regularizer = 0.02 * (mass * (mass * batch_size).clamp_min(1e-8).log()).sum()
        regularizer = regularizer + 0.001 * prediction['state'].square().mean()
        latent_loss = mmd(prediction['future_h'], tensor(features[b][br]), mass, bandwidth=64.)
        loss = (values / normalizer).mean() + regularizer + (0.2 * latent_loss / .02 if temporal_jepa else 0)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite transition objective')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn_parameters = list(model.parameters())
        torch.nn.utils.clip_grad_norm_(nn_parameters, 5)
        optimizer.step()
        if step % 100 == 0 or step + 1 == steps:
            history.append({'step': step + 1, 'loss': float(loss.detach()), 'group_losses': values.detach().tolist(),
                            'temporal_latent_mmd': float(latent_loss.detach()), 'temporal_jepa_enabled': temporal_jepa,
                            'mass_effective_fraction': float(1 / mass.square().sum() / batch_size),
                            'saturation_fraction': float((prediction['state'].detach().tanh().abs() > 0.98).float().mean())})
    return model.eval(), {'normalizers': normalizer.tolist(), 'history': history, 'temporal_jepa': temporal_jepa,
                          'staging': 'spatial backbone frozen during source-to-source multi-objective transition fitting'}


def import_parents(root, run, plan, fold):
    parent = Path(plan['parent_run']) / 'generation' / fold
    receipt = read(parent / 'GENERATE_COMPLETE.json')
    allowed = {'raw_pca240', 'mixture' if fold != 'heart_extrap' else 'O037_recipe',
               *[f'jepa_official_long_t{s}' for s in plan['training_seeds']]}
    records, carriers = [], {}
    for record in receipt['predictions']:
        if record['method'] not in allowed:
            continue
        for name, key in ((record['file'], 'sha256'), (record['support_file'], 'support_sha256')):
            p = parent / 'predictions' / name
            if sha(p) != record[key]:
                raise ValueError('Frozen parent payload changed')
            shutil.copyfile(p, run / 'predictions' / name)
        meta = (parent / 'predictions' / record['file']).with_suffix('.json')
        if sha(meta) != record['metadata_sha256']:
            raise ValueError('Frozen parent metadata changed')
        shutil.copyfile(meta, (run / 'predictions' / record['file']).with_suffix('.json'))
        records.append(record)
        if record['method'] in {'mixture', 'O037_recipe'}:
            data = ad.read_h5ad(parent / 'predictions' / record['file'])
            with np.load(parent / 'predictions' / record['support_file'], allow_pickle=False) as support:
                carriers[record['seed']] = {'x': np.asarray(data.X), 'c': np.asarray(data.obsm['spatial_3D']),
                                           'source_sha': support['source'].copy(), 'rows': support['rows'].copy()}
    return records, carriers


def donor_pool(carriers, pops):
    identities, x, source, rows = {}, [], [], []
    duplicate_differences = []
    for seed, carrier in sorted(carriers.items()):
        for i, (identity, row) in enumerate(zip(carrier['source_sha'], carrier['rows'])):
            stage = next(k for k, p in enumerate(pops) if p.source_sha == identity)
            key = (stage, int(row))
            if key in identities:
                duplicate_differences.append(float(np.max(np.abs(x[identities[key]] - carrier['x'][i]))))
                continue
            identities[key] = len(x)
            x.append(carrier['x'][i])
            source.append(stage)
            rows.append(row)
    return {'x': np.stack(x), 'source': np.asarray(source), 'rows': np.asarray(rows, dtype=np.int64)}, {
        'unique_carriers': len(x), 'duplicate_expression_max_difference': max(duplicate_differences, default=0),
        'selection': 'union of two frozen baseline donor sets; first output seed wins duplicate source identities; no new measured datasets',
        'scope': 'bounded donor-support composition pilot; uniform union-pool resampling control is scored'}


@torch.inference_mode()
def transition_arrays(model, stages, features, source, rows, x, target_age, expression, geometry):
    result = {key: np.empty(shape, dtype=np.float32) for key, shape in
              [('x', x.shape), ('logits', (len(x),)), ('displacement', (len(x), 3)), ('growth', (len(x),))]}
    for i, stage in enumerate(stages):
        selected = np.flatnonzero(source == i)
        for start in range(0, len(selected), 512):
            subset = selected[start:start + 512]
            batch = task_batch(stage, features[i], rows[subset])
            p = model(batch['h'], batch['global_h'], stage['age'], target_age, batch['log_rms'],
                      batch['basis'], tensor(x[subset]), expression, geometry)
            for key in result:
                result[key][subset] = p[key].numpy()
    return result


def matching(slots, pops, positions, features, source, rows, fraction, slot_source, slot_rows):
    query = []
    carrier = np.empty((len(slots), features[0].shape[1]), dtype=np.float64)
    for i, (pos, h) in enumerate(zip(positions, features)):
        ids, _ = spatial_neighbors(slots, pos, np.where(slot_source == i, slot_rows, -1), k=240)
        query.append(np.concatenate([h[part].mean(1) for part in np.array_split(ids, 32)]))
        selected = source == i
        carrier[selected] = h[rows[selected]]
    return normalized_cost((1 - fraction) * query[0] + fraction * query[1], carrier)[0]


def generate(root, plan, fold):
    config, run, pops, stages, transform = prepare(root, plan, fold)
    (run / 'predictions').mkdir()
    records, carriers = import_parents(root, run, plan, fold)
    pool, pool_info = donor_pool(carriers, pops)
    write_json(run / 'DONOR_POOL.json', {**pool_info, 'source': pool['source'].tolist(), 'rows': pool['rows'].tolist(),
                                        'expression_sha256': array_sha(pool['x'])})
    positions, _, _ = frame(*pops, 1, 30)
    t0, t1 = config['times']
    fraction = ((config['target_time'] - t0) / (t1 - t0) if config['mode'] == 'interp'
                else 1 + 0.5 * damped_horizon(config['target_time'] - t1, 4) / (t1 - t0))
    raw_features = raw_pca_features(*pops, 64, 2048, 11)
    models = []
    for seed in plan['training_seeds']:
        for kind in ('jepa', 'direct', 'shuffled'):
            started = time.monotonic()
            graph, history = fit_graph(stages, transform['mean'], transform['scale'], transform['pca'],
                                       transform['pca_scale'], seed, kind, plan['pretrain_steps'], plan['patch_cells'])
            features = [encode_full(graph, s['x'], s['u'], transform['mean'], transform['scale'],
                                    shuffled=kind == 'shuffled', seed=seed + i) for i, s in enumerate(stages)]
            diag = np.concatenate([h[s['space_diag']] for s, h in zip(stages, features)])
            diagnostics = feature_diagnostics(diag)
            if diagnostics['effective_rank'] < 2 or diagnostics['mean_std'] < 0.01:
                raise ValueError('Graph representation collapsed')
            checkpoint = run / f'graph_{kind}_t{seed}.pt'
            torch.save({'encoder': graph.state_dict(), 'history': history, 'diagnostics': diagnostics,
                        'seed': seed, 'kind': kind}, checkpoint)
            models.append({'name': checkpoint.stem, 'sha256': sha(checkpoint), 'diagnostics': diagnostics,
                           'seconds': time.monotonic() - started})
            print(f'{fold}: graph {kind} seed {seed} complete, rank {diagnostics["effective_rank"]:.1f}', flush=True)
            feature_mean = np.concatenate([h[s['task_train']] for s, h in zip(stages, features)]).mean(0)
            feature_scale = np.maximum(np.concatenate([h[s['task_train']] for s, h in zip(stages, features)]).std(0), .05)
            standardized = [((h - feature_mean) / feature_scale).astype(np.float64) for h in features]
            variants = ['spatial', 'expression', 'geometry', 'full'] if kind in ('jepa', 'direct') else ['full']
            if kind == 'shuffled':
                variants.insert(0, 'spatial')
            for variant in variants:
                head = None
                if variant != 'spatial':
                    head, head_info = fit_heads(stages, features, transform, seed, variant, plan['task_steps'], plan['task_batch'],
                                               temporal_jepa=kind != 'direct')
                    head_path = run / f'heads_{kind}_{variant}_t{seed}.pt'
                    torch.save({'model': head.state_dict(), 'seed': seed, 'variant': variant, **head_info}, head_path)
                    models.append({'name': head_path.stem, 'sha256': sha(head_path), 'history': head_info['history'],
                                   'normalizers': head_info['normalizers']})
                    print(f'{fold}: heads {kind}/{variant} seed {seed} complete', flush=True)
                use_expression, use_geometry = variant in ('expression', 'full'), variant in ('geometry', 'full')
                for output_seed in plan['output_seeds']:
                    base = carriers[output_seed]
                    source0 = np.asarray([next(i for i, p in enumerate(pops) if p.source_sha == v) for v in base['source_sha']])
                    rows0 = base['rows']
                    original_slots = np.stack([positions[s][row] for s, row in zip(source0, rows0)])
                    source, rows, x = source0.copy(), rows0.copy(), base['x'].copy()
                    if use_expression:
                        raw_pool = np.stack([stages[s]['x'][row] for s, row in zip(pool['source'], pool['rows'])])
                        predicted_pool = transition_arrays(head, stages, features, pool['source'], pool['rows'], raw_pool,
                                                           config['target_time'], True, False)
                        picked = []
                        rng = np.random.default_rng(output_seed + 551)
                        for stage in range(2):
                            candidates = np.flatnonzero(pool['source'] == stage)
                            count = int((source0 == stage).sum())
                            if count:
                                gumbel = -np.log(-np.log(rng.uniform(1e-8, 1 - 1e-8, len(candidates))))
                                score = predicted_pool['logits'][candidates] + gumbel
                                picked.extend(candidates[np.argsort(-score)[:count]])
                        picked = np.asarray(picked, dtype=int)
                        source, rows, x = pool['source'][picked], pool['rows'][picked], predicted_pool['x'][picked]
                    cost = matching(original_slots, pops, positions, raw_features, source, rows, fraction, source0, rows0)
                    cost += plan['auxiliary_weight'] * matching(original_slots, pops, positions, standardized, source, rows, fraction, source0, rows0)
                    ids, columns = linear_sum_assignment(cost)
                    assignment = np.empty(len(x), dtype=np.int64)
                    assignment[ids] = columns
                    coordinate_set = base['c'].copy()
                    if use_geometry:
                        predicted_geometry = transition_arrays(head, stages, features, source0, rows0, base['x'],
                                                               config['target_time'], False, True)
                        raw_shape = original_slots + predicted_geometry['displacement']
                        normalized = raw_shape - raw_shape.mean(0)
                        normalized /= np.sqrt(np.mean(np.sum(normalized**2, axis=1)))
                        stage_log_radius = []
                        weights = ([1 - (config['target_time'] - t0) / (t1 - t0), (config['target_time'] - t0) / (t1 - t0)]
                                   if config['mode'] == 'interp' else [0, 1])
                        for stage in range(2):
                            own = source0 == stage
                            growth = float(predicted_geometry['growth'][own].mean()) if own.any() else 0
                            stage_log_radius.append(np.log(stages[stage]['rms']) + growth)
                        radius = np.exp(np.dot(weights, stage_log_radius))
                        coordinate_set = normalized * radius
                    coords = assign_coordinates(coordinate_set, assignment)
                    name = f'{kind}_{variant}_t{seed}'
                    record = save(run, config, name, output_seed, x, coords, pops, source, rows,
                                  {'spatial_input_to_encoder': True, 'graph_kind': kind,
                                   'expression_enabled': use_expression, 'geometry_enabled': use_geometry,
                                   'transition_target_used': False, 'backbone_frozen_in_task_training': True,
                                   'donor_pool': 'two frozen baseline donor unions' if use_expression else 'paired original baseline donors',
                                   'expression_readout': 'direct source-to-target prediction replaces baseline expression forecast' if use_expression else 'exact baseline expression'})
                    if not use_expression and record['qc']['expression_sha256'] != array_sha(base['x']):
                        raise AssertionError('Disabled expression head changed expression')
                    if not use_geometry:
                        canonical = base['c'][np.lexsort(base['c'].T[::-1])]
                        if record['qc']['coordinate_multiset_sha256'] != array_sha(canonical):
                            raise AssertionError('Disabled geometry head changed point multiset')
                    records.append(record)
                    print(f'{fold}: generated {name}/{output_seed}', flush=True)
            del features, standardized, graph
    # Uniform resampling control uses the same bounded pool and random variates as the mass heads.
    for output_seed in plan['output_seeds']:
        base = carriers[output_seed]
        source0 = np.asarray([next(i for i, p in enumerate(pops) if p.source_sha == v) for v in base['source_sha']])
        slots = np.stack([positions[s][row] for s, row in zip(source0, base['rows'])])
        rng = np.random.default_rng(output_seed + 551)
        picked = []
        for stage in range(2):
            candidates = np.flatnonzero(pool['source'] == stage)
            count = int((source0 == stage).sum())
            if count:
                score = -np.log(-np.log(rng.uniform(1e-8, 1 - 1e-8, len(candidates))))
                picked.extend(candidates[np.argsort(-score)[:count]])
        picked = np.asarray(picked)
        source, rows, x = pool['source'][picked], pool['rows'][picked], pool['x'][picked]
        ids, columns = linear_sum_assignment(matching(slots, pops, positions, raw_features, source, rows, fraction, source0, base['rows']))
        assignment = np.empty(len(x), dtype=int)
        assignment[ids] = columns
        records.append(save(run, config, 'pool_uniform_pca240', output_seed, x, assign_coordinates(base['c'], assignment),
                            pops, source, rows, {'donor_pool_control': True}))
    write_json(run / 'MODELS.json', models)
    write_json(run / 'GENERATE_COMPLETE.json', {'predictions': records, 'source_sha256': [p.source_sha for p in pops],
                                               'input_sha256': sha(run / 'INPUTS.json'),
                                               'access_sha256': sha(run / 'generation_access.jsonl')})
