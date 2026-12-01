"""Export the user-selected T2 candidate family without target scoring or uploads."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
HOME = Path.home()
MODEL = HOME / 'projects/T2/spatial_jepa_20261105_v1'
PARENT = HOME / 'projects/T2/external_pretrain_20261105_v2'
HEART = HOME / 'result/T2/ztk/runs/t2_matched_20261103_2255/final_heart_E12p5'
SEED = 20261006
FILES = [
    ('T2_embryo_E7p5_JEPA.h5ad', 'T2:embryo:val_interp', 'embryo', 'jepa_full_t11', 7.5),
    ('T2_embryo_E7p75_JEPA.h5ad', 'T2:embryo:test_interp', 'embryo', 'jepa_full_t11', 7.75),
    ('T2_heart_E8p5_PCA64_k240.h5ad', 'T2:heart:val_interp', 'heart_interp', 'raw_pca240', 8.5),
    ('T2_heart_E10p5_O037_PCA64_k240.h5ad', 'T2:heart:val_extrap', 'heart_extrap', 'raw_pca240', 10.5),
    ('T2_heart_E12p5_O037_PCA64_k240.h5ad', 'T2:heart:test_extrap', 'heart_final', 'O037_raw_pca240', 12.5),
]


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write(p, data):
    with Path(p).open('x') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def verify_frozen():
    locks = read(MODEL / 'SOURCE_LOCK.json')
    for name, expected in locks.items():
        if sha(MODEL / name) != expected:
            raise ValueError('Frozen model source changed: ' + name)
    for record in read(MODEL / 'generation/embryo/MODELS.json'):
        if record['name'] in {'graph_jepa_t11', 'heads_jepa_full_t11'}:
            assert sha(MODEL / 'generation/embryo' / (record['name'] + '.pt')) == record['sha256']
    if (ROOT / 'PLAN.json').exists():
        plan = read(ROOT / 'PLAN.json')
        assert sha(__file__) == plan['generation_code_sha256']
        for name, expected in plan['public_spec_file_sha256'].items():
            assert sha(ROOT / 'specs' / name) == expected


def checked_prediction(run, method, seed):
    record = next(r for r in read(run / 'GENERATE_COMPLETE.json')['predictions']
                  if r['method'] == method and r['seed'] == seed)
    path = run / 'predictions' / record['file']
    assert sha(path) == record['sha256']
    assert sha(path.with_suffix('.support.npz')) == record['support_sha256']
    if 'metadata_sha256' in record:
        assert sha(path.with_suffix('.json')) == record['metadata_sha256']
    return path, record


def init():
    verify_frozen()
    for name in ['files', 'provenance', 'logs']:
        (ROOT / name).mkdir()
    index = read(ROOT / 'specs/index.json')
    specs = {}
    for _, board, *_ in FILES:
        spec = index[board]
        genes = (ROOT / 'specs' / spec['genes_file']).read_text().splitlines()
        assert len(genes) == spec['n_genes'] == len(set(genes))
        specs[board] = {k: spec[k] for k in ['n_genes', 'genes_file', 'genes_sha256', 'min_cells', 'max_cells']}
    write(ROOT / 'PLAN.json', {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'selection': 'User selected embryo full 3D JEPA; heart strong baseline',
        'training_seed': 11, 'output_seed': SEED, 'output_cells': 2000,
        'generation_code_sha256': sha(__file__),
        'public_spec_url': 'https://virtualembryo.ai/challenge/panels/index.json',
        'public_spec_file_sha256': {p.name: sha(p) for p in sorted((ROOT / 'specs').iterdir())},
        'boards': specs, 'frozen_model_source_lock_sha256': sha(MODEL / 'SOURCE_LOCK.json'),
        'embryo_test': 'Same frozen E7.25/E8.0 source-only model, target_time=7.75, time-matched mixture donor pools at both registered output seeds; export 497-panel subset without renormalization',
        'heart_test': 'Frozen E9.5/E10.5 O037 expression and geometry; same PCA64/k240 spatial matching readout as validation; only reorder original coordinate set',
        'official_uploads': 0, 'hidden_test_scores': None,
    })
    for name, board, fold, method, age in FILES:
        if fold in {'heart_final'} or age == 7.75:
            continue
        path, record = checked_prediction(MODEL / 'generation' / fold, method, SEED)
        shutil.copyfile(path, ROOT / 'files' / name)
        for suffix in ['.json', '.support.npz']:
            shutil.copyfile(path.with_suffix(suffix), (ROOT / 'provenance' / name).with_suffix(suffix))
        write((ROOT / 'provenance' / name).with_suffix('.origin.json'), {
            'board': board, 'target_age': age, 'original_path': str(path), 'original_record': record,
            'byte_identical_copy': sha(ROOT / 'files' / name) == record['sha256'],
        })
    print('INIT: three validated-stage predictions copied byte-for-byte; source and model hashes verified', flush=True)


def setup():
    resource.setrlimit(resource.RLIMIT_AS, (16 * 2**30, 16 * 2**30))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    sys.path.insert(0, str(MODEL / 'snapshot/src'))
    sys.path.insert(0, str(MODEL))
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def load_carrier(path):
    import anndata as ad
    import numpy as np
    a = ad.read_h5ad(path)
    with np.load(path.with_suffix('.support.npz'), allow_pickle=False) as s:
        return {'x': np.asarray(a.X), 'c': np.asarray(a.obsm['spatial_3D']),
                'source_sha': s['source'].copy(), 'rows': s['rows'].copy()}


def embryo():
    import anndata as ad
    import numpy as np
    import torch
    import experiment as ex
    from graph_model import GraphEncoder, TransitionHeads, encode_full, geometry_basis, neighbors
    from embryo_jepa.data import Reader, export
    from embryo_jepa.spatial import frame, mixture, raw_pca_features
    from embryo_jepa._vendor.matching import assign_coordinates
    from scipy.optimize import linear_sum_assignment

    run = MODEL / 'generation/embryo'
    manifest = read(run / 'INPUTS.json')
    reader = Reader(manifest, set(manifest['roles']), ROOT / 'provenance/embryo_source_access.jsonl')
    pops = [reader.read(role) for role in manifest['roles']]
    positions, _, _ = frame(*pops, 1, 30)
    cohort = read(run / 'COHORT.json')
    stages = []
    for p, u, record in zip(pops, positions, cohort['stages']):
        assert np.array_equal(p.rows, np.arange(len(p.rows)))
        stages.append({'x': p.X.toarray().astype(np.float32), 'u': u.astype(np.float32),
                       'rms': record['rms'], 'age': record['age'],
                       'task_train': np.asarray(record['task_train'], dtype=np.int64),
                       'basis': geometry_basis(u, neighbors(u, 60))})
    with np.load(run / 'TRANSFORM.npz', allow_pickle=False) as t:
        transform = {k: t[k].copy() for k in t.files}
    graph = GraphEncoder(len(manifest['genes']))
    graph.load_state_dict(torch.load(run / 'graph_jepa_t11.pt', map_location='cpu', weights_only=False)['encoder'])
    graph.eval()
    head = TransitionHeads(transform['program_basis'], transform['span'])
    head.load_state_dict(torch.load(run / 'heads_jepa_full_t11.pt', map_location='cpu', weights_only=False)['model'])
    head.eval()
    features = [encode_full(graph, s['x'], s['u'], transform['mean'], transform['scale']) for s in stages]
    pooled = np.concatenate([h[s['task_train']] for s, h in zip(stages, features)])
    standardized = [((h - pooled.mean(0)) / np.maximum(pooled.std(0), .05)).astype(np.float64) for h in features]
    raw_features = raw_pca_features(*pops, 64, 2048, 11)
    print('EMBRYO: frozen source graph encoded; no weight updates', flush=True)

    def infer(carriers, age):
        fraction = (age - 7.25) / .75
        base = carriers[SEED]
        source0 = np.asarray([next(i for i, p in enumerate(pops) if p.source_sha == v) for v in base['source_sha']])
        rows0 = base['rows']
        slots = np.stack([positions[s][r] for s, r in zip(source0, rows0)])
        pool, info = ex.donor_pool(carriers, pops)
        raw = np.stack([stages[s]['x'][r] for s, r in zip(pool['source'], pool['rows'])])
        future = ex.transition_arrays(head, stages, features, pool['source'], pool['rows'], raw, age, True, False)
        rng, picked = np.random.default_rng(SEED + 551), []
        for i in range(2):
            candidates = np.flatnonzero(pool['source'] == i)
            count = int((source0 == i).sum())
            assert len(candidates) >= count
            score = future['logits'][candidates] - np.log(-np.log(rng.uniform(1e-8, 1-1e-8, len(candidates))))
            picked.extend(candidates[np.argsort(-score)[:count]])
        picked = np.asarray(picked, dtype=np.int64)
        source, rows, x = pool['source'][picked], pool['rows'][picked], future['x'][picked]
        cost = ex.matching(slots, pops, positions, raw_features, source, rows, fraction, source0, rows0)
        cost += .25 * ex.matching(slots, pops, positions, standardized, source, rows, fraction, source0, rows0)
        ids, columns = linear_sum_assignment(cost)
        assignment = np.empty(len(x), dtype=np.int64)
        assignment[ids] = columns
        geometry = ex.transition_arrays(head, stages, features, source0, rows0, base['x'], age, False, True)
        shape = slots + geometry['displacement']
        shape -= shape.mean(0)
        shape /= np.sqrt(np.mean(np.sum(shape**2, axis=1)))
        log_radii = [np.log(s['rms']) + float(geometry['growth'][source0 == i].mean()) for i, s in enumerate(stages)]
        radius = np.exp(np.dot([1-fraction, fraction], log_radii))
        coords = assign_coordinates(shape * radius, assignment)
        return x, coords, source, rows, {**info, 'source_counts': np.bincount(source).tolist(), 'radius': radius}

    old = {}
    for seed in [SEED, SEED+1]:
        path, _ = checked_prediction(PARENT / 'generation/embryo', 'mixture', seed)
        old[seed] = load_carrier(path)
    x, c, source, rows, info = infer(old, 7.5)
    path, _ = checked_prediction(run, 'jepa_full_t11', SEED)
    previous = load_carrier(path)
    replay = {'expression_exact': np.array_equal(x, previous['x']),
              'expression_max_abs_error': float(np.max(np.abs(x-previous['x']))),
              'coordinate_max_abs_error': float(np.max(np.abs(c-previous['c']))),
              'source_ids_exact': np.array_equal(np.asarray([pops[s].source_sha for s in source]), previous['source_sha']),
              'source_rows_exact': np.array_equal(rows, previous['rows'])}
    assert replay['expression_exact'] and replay['coordinate_max_abs_error'] < 1e-8
    assert replay['source_ids_exact'] and replay['source_rows_exact']
    write(ROOT / 'provenance/EMBRYO_E7p5_REPLAY.json', replay)
    print('EMBRYO: E7.5 replay PASSED ' + json.dumps(replay), flush=True)
    carriers = {}
    for seed in [SEED, SEED+1]:
        xx, cc, ss, rr, _, _ = mixture(*pops, 2/3, 2000, seed, 30)
        carriers[seed] = {'x': xx, 'c': cc, 'source_sha': np.asarray([pops[s].source_sha for s in ss]),
                          'rows': np.asarray([pops[s].rows[r] for s, r in zip(ss, rr)], dtype=np.int64)}
    x, c, source, rows, info = infer(carriers, 7.75)
    genes = (ROOT / 'specs/T2__embryo__test_interp.genes.txt').read_text().splitlines()
    indices = np.asarray([manifest['genes'].index(g) for g in genes])
    assert [g for g in manifest['genes'] if g not in set(genes)] == ['AI646519']
    name = FILES[1][0]
    record = export(ROOT / 'files' / name, x[:, indices], c, genes,
                    {'method': 'jepa_full_t11', 'seed': SEED, 'target_age': 7.75,
                     'board': FILES[1][1], 'training_seed': 11, 'weight_updates': 0,
                     'model_panel_genes': 498, 'export_panel_genes': 497,
                     'dropped_at_export': ['AI646519'], 'renormalized_after_subset': False,
                     'frozen_graph_sha256': sha(run / 'graph_jepa_t11.pt'),
                     'frozen_heads_sha256': sha(run / 'heads_jepa_full_t11.pt'), 'donor_pool': info},
                    [pops[s].source_sha for s in source], rows)
    for suffix in ['.json', '.support.npz']:
        shutil.move((ROOT / 'files' / name).with_suffix(suffix), (ROOT / 'provenance' / name).with_suffix(suffix))
    write(ROOT / 'provenance/EMBRYO_E7p75_GENERATED.json', record)
    print('EMBRYO: E7.75 generated, 2000 x 497', flush=True)


def heart():
    import numpy as np
    import experiment as ex
    from embryo_jepa.data import Reader, export
    from embryo_jepa.spatial import frame, raw_pca_features
    from embryo_jepa.release_t2 import damped_horizon
    from embryo_jepa._vendor.matching import assign_coordinates
    from scipy.linalg import orthogonal_procrustes
    from scipy.optimize import linear_sum_assignment
    manifest = read(HEART / 'inputs.json')
    reader = Reader(manifest, set(manifest['roles']), ROOT / 'provenance/heart_source_access.jsonl')
    pops = [reader.read(role) for role in manifest['roles']]
    path, parent_record = checked_prediction(HEART, 'O037_recipe', SEED)
    base = load_carrier(path)
    assert len(pops) == 2
    source = np.asarray([next(i for i, p in enumerate(pops) if p.source_sha == s) for s in base['source_sha']])
    rows = base['rows']
    assert np.array_equal(pops[1].rows, np.arange(len(pops[1].rows))) and np.all(source == 1)
    positions, _, _ = frame(*pops, 1, 30)
    slots = positions[1][rows]
    a, b = slots - slots.mean(0), base['c'] - base['c'].mean(0)
    a /= np.sqrt(np.mean(np.sum(a*a, axis=1)))
    b /= np.sqrt(np.mean(np.sum(b*b, axis=1)))
    rotation, _ = orthogonal_procrustes(a, b)
    procrustes_rmse = float(np.sqrt(np.mean((a @ rotation-b)**2)))
    assert procrustes_rmse < 1e-8
    print('HEART: parent coordinate/source-slot correspondence verified', flush=True)
    raw = raw_pca_features(*pops, 64, 2048, 11)
    fraction = 1 + .5 * damped_horizon(2, 4)
    cost = ex.matching(slots, pops, positions, raw, source, rows, fraction, source, rows)
    ids, columns = linear_sum_assignment(cost)
    assignment = np.empty(len(rows), dtype=np.int64)
    assignment[ids] = columns
    c = assign_coordinates(base['c'], assignment)
    sort = lambda z: z[np.lexsort((z[:,2],z[:,1],z[:,0]))]
    assert np.array_equal(sort(c), sort(base['c']))
    genes = (ROOT / 'specs/T2__heart__test_extrap.genes.txt').read_text().splitlines()
    assert genes == manifest['genes']
    name = FILES[4][0]
    record = export(ROOT / 'files' / name, base['x'], c, genes,
                    {'method': 'O037_raw_pca240', 'seed': SEED, 'target_age': 12.5,
                     'board': FILES[4][1], 'source_stages': [9.5,10.5],
                     'parent_prediction_sha256': parent_record['sha256'], 'pca_dimensions': 64,
                     'pca_fit_cells_per_source': 2048, 'pca_seed': 11, 'spatial_query_neighbors': 240,
                     'matching_fraction': fraction, 'expression_unchanged': True,
                     'coordinate_multiset_unchanged': True, 'parent_slot_procrustes_rmse': procrustes_rmse},
                    base['source_sha'], rows)
    import anndata as ad
    assert np.array_equal(np.asarray(ad.read_h5ad(ROOT / 'files' / name).X), base['x'])
    for suffix in ['.json', '.support.npz']:
        shutil.move((ROOT / 'files' / name).with_suffix(suffix), (ROOT / 'provenance' / name).with_suffix(suffix))
    write(ROOT / 'provenance/HEART_E12p5_GENERATED.json', record)
    print('HEART: E12.5 generated, 2000 x 500; O037 expression and coordinate multiset preserved', flush=True)


def validate():
    import anndata as ad
    import numpy as np
    from scipy import sparse
    from embryo_jepa.artifacts import array_sha
    p = MODEL / 'snapshot/src/embryo_jepa/_vendor/veckit/score_h5ad.py'
    spec = importlib.util.spec_from_file_location('official_score_loader', p)
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    index, validations, records = read(ROOT / 'specs/index.json'), [], []
    for name, board, fold, method, age in FILES:
        spec = index[board]
        path = ROOT / 'files' / name
        genes = (ROOT / 'specs' / spec['genes_file']).read_text().splitlines()
        # Official vendored reader checks panel, nonnegative finite X and finite coordinates, no target access.
        loader._prediction(path, genes, need_coords=True, allow_reorder=False)
        a = ad.read_h5ad(path)
        x = a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X)
        c = np.asarray(a.obsm['spatial_3D'])
        assert a.shape == (2000, spec['n_genes'])
        assert list(a.var_names) == genes and a.var_names.is_unique and a.obs_names.is_unique
        assert spec['min_cells'] <= len(x) <= spec['max_cells']
        assert c.shape == (len(x),3) and np.isfinite(c).all()
        assert x.dtype == np.float32 and np.isfinite(x).all() and x.min() >= 0
        assert np.all(np.expm1(x.astype(float)).sum(1) > 0)
        assert path.stat().st_size < 1200*2**20 and 'celltype' not in a.obs
        with np.load((ROOT / 'provenance' / name).with_suffix('.support.npz'), allow_pickle=False) as s:
            assert len(s['rows']) == len(x)
            assert len(set(zip(s['source'], s['rows']))) == len(x)
        qc = {'file': name, 'board': board, 'shape': list(a.shape), 'pass': True,
              'sha256': sha(path), 'size_bytes': path.stat().st_size,
              'expression_sha256': array_sha(x), 'coordinates_sha256': array_sha(c),
              'zero_fraction': float(np.mean(x == 0)), 'rms': float(np.sqrt(np.mean(np.sum((c-c.mean(0))**2,axis=1)))),
              'library_quantiles': np.quantile(np.expm1(x.astype(float)).sum(1), [0,.5,1]).tolist(),
              'exact_ordered_panel': True, 'finite_nonnegative_float32_X': True,
              'finite_spatial_3D': True, 'unique_donors': 2000,
              'official_vendored_prediction_reader_passed': True,
              'public_panel_file_sha256': sha(ROOT / 'specs' / spec['genes_file'])}
        validations.append(qc)
        records.append({'file': name, 'board': board, 'target_age': age, 'method': method, 'seed': SEED,
                        'shape': list(a.shape), 'sha256': sha(path), 'size_bytes': path.stat().st_size,
                        'score_status': 'not_uploaded_no_new_official_score'})
        print('FORMAT PASS: ' + name + ' ' + str(a.shape), flush=True)
    verify_frozen()
    write(ROOT / 'FORMAT_VALIDATION.json', {'checked_utc': datetime.now(timezone.utc).isoformat(),
        'check_kind': 'offline structural checks only, no target scoring and no upload',
        'official_reader_sha256': sha(p), 'files': validations})
    write(ROOT / 'MANIFEST.json', {'created_utc': datetime.now(timezone.utc).isoformat(),
        'files': records, 'selection': read(ROOT / 'PLAN.json')['selection'],
        'official_uploads': 0, 'new_official_scores': None,
        'generation_plan_sha256': sha(ROOT / 'PLAN.json'), 'format_validation_sha256': sha(ROOT / 'FORMAT_VALIDATION.json')})
    (ROOT / 'SHA256SUMS.txt').write_text(''.join(r['sha256']+'  files/'+r['file']+'\n' for r in records))


def invoke(mode):
    allowed = []
    if mode == 'embryo':
        allowed = [HOME / 'datasets/official/E7.25.h5ad', HOME / 'datasets/official/E8.0.h5ad']
    elif mode == 'heart':
        allowed = [HOME / 'datasets/official/E9.5.h5ad', HOME / 'datasets/official/p3_20261028/T2/E10.5.h5ad']
    allowed = {p.resolve() for p in allowed}
    command = ['/usr/bin/bwrap','--ro-bind','/','/','--dev','/dev','--proc','/proc','--tmpfs','/tmp',
               '--unshare-net','--die-with-parent','--bind',str(ROOT),str(ROOT)]
    masked = []
    for p in (HOME / 'datasets').rglob('*.h5ad'):
        if p.is_file() and p.resolve() not in allowed:
            command += ['--ro-bind','/dev/null',str(p)]
            masked.append(str(p))
    write(ROOT / 'provenance' / (mode+'_isolation.json'), {'allowed_measured_h5ad': sorted(map(str,allowed)),
          'masked_measured_h5ad_count': len(masked), 'network_unshared': True, 'root_filesystem_read_only': True,
          'writable_build_directory': str(ROOT)})
    print('START ' + mode, flush=True)
    with (ROOT / 'logs' / (mode+'.log')).open('xb') as log:
        subprocess.run(command + [sys.executable,'-B',str(__file__),mode], stdout=log,stderr=subprocess.STDOUT,
                       check=True,timeout=7200, env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1',
                       **{k:'2' for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']}})
    print('DONE ' + mode, flush=True)


def main():
    mode = argparse.ArgumentParser()
    mode.add_argument('mode',choices=['init','run','embryo','heart','validate'])
    args = mode.parse_args()
    assert socket.gethostname() == 'cyclone001-agent-56'
    if args.mode == 'init':
        init()
    elif args.mode == 'run':
        verify_frozen()
        for phase in ['embryo','heart','validate']:
            invoke(phase)
        write(ROOT / 'COMPLETE.json', {'completed_utc':datetime.now(timezone.utc).isoformat(),
              'manifest_sha256':sha(ROOT / 'MANIFEST.json'), 'official_uploads':0})
    else:
        verify_frozen()
        setup()
        {'embryo':embryo,'heart':heart,'validate':validate}[args.mode]()


if __name__ == '__main__':
    main()
