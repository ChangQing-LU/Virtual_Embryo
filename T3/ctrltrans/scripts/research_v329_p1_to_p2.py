"""Freeze P1-network transfer predictions before opening P2 evaluation data."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import research_v328_p1_trainable_generator as source
import anndata as ad
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
import torch

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/research_v329_p1_to_p2_20261118.json'
C = json.loads(CONFIG.read_text())
RUN, REPORT = ROOT / C['run'], ROOT / C['report']
SOURCE_REPORT = ROOT / C['source_report']
CONTEXT = ROOT / C['context']
sha, put, load = source.sha, source.put, source.load


def utc():
    return datetime.now(timezone.utc).isoformat()


def records():
    fr = json.loads((SOURCE_REPORT / 'PREDICTIONS_FROZEN.json').read_text())
    selected = json.loads((SOURCE_REPORT / 'SELECTED.json').read_text())
    assert sha(ROOT / C['source_code']) == fr['code_sha256']
    return [r for r in fr['records'] if r['name'] in selected['neural_names']]


def inputs():
    result = {'query_WT': Path(C['query_WT']), 'parent': ROOT / C['parent']}
    for r in records():
        folder = Path(r['path']).parent
        for key, path in [('checkpoint', folder / f'checkpoint_{r["step"]}.npz'),
                          ('representation', folder / 'representation.npz'),
                          ('generation', folder / f'generation_{r["step"]}.npz'),
                          ('direct', Path(r['path']))]:
            result[f'{r["seed"]}_{key}'] = path
    return result


def guard(allowed):
    original_h5ad, original_np_load = ad.read_h5ad, np.load
    allowed = {Path(p).resolve() for p in allowed}
    accessed = []
    def check(path):
        p = Path(path).resolve()
        if p not in allowed and RUN not in p.parents:
            raise PermissionError('V329 data allowlist: ' + str(p))
        accessed.append(str(p))
    def h5ad(path, *args, **kwargs):
        check(path)
        return original_h5ad(path, *args, **kwargs)
    def np_load(path, *args, **kwargs):
        if isinstance(path, (str, Path)):
            check(path)
        return original_np_load(path, *args, **kwargs)
    ad.read_h5ad, np.load = h5ad, np_load
    denied = []
    for path in [CONTEXT / 'cohort.npz', source.RUN / 'test.npz', source.RUN / 'validation.npz',
                 Path('/forbidden/E8.75_gata4_ko.h5ad'), Path('/forbidden/E8.75_ctnnb1_ko.h5ad'),
                 Path('/forbidden/P2T2_truth.h5ad')]:
        try:
            check(path)
        except PermissionError:
            denied.append(str(path))
        else:
            raise AssertionError('Forbidden path permitted')
    return accessed, denied


def prepare():
    RUN.mkdir(exist_ok=False)
    REPORT.mkdir(exist_ok=False)
    ins = inputs()
    assert sha(ins['parent']) == C['parent_sha256']
    for r in records():
        assert sha(r['path']) == r['sha256']
        assert sha(ins[f'{r["seed"]}_checkpoint']) == r['checkpoint_sha256']
        assert sha(ins[f'{r["seed"]}_generation']) == r['generation_sha256']
    put(REPORT / 'PROTOCOL_FROZEN.json', dict(
        utc=utc(), config=C, config_sha256=sha(CONFIG), code_sha256=sha(__file__),
        source_selected_sha256=sha(SOURCE_REPORT / 'SELECTED.json'),
        inputs={k: dict(path=str(p), sha256=sha(p)) for k, p in ins.items()},
        source_records=records(),
        query='The same 3000 WT carrier cells as V324, identified by unique exact float32 coordinates. Source-train PCA/centers unchanged. Encode query WT with source WT condition; deterministic latent mean.',
        direct='Exact frozen calibrated P1 H5ADs, with no target adaptation. Deliberate cross-stage/cross-target diagnostic.',
        switch='Same WT-encoded latent/state, decode with learned Mab condition, use fixed Sobol Bernoulli/Gaussian draws and frozen P1 KO gains. Query WT state composition retained. Protected columns copied from query WT.',
        residual='a0=sigmoid(logit_WT)*expm1(value_WT), a1=sigmoid(logit_Mab)*expm1(value_Mab)*exp(frozen_gain). These are explicitly noise-free plug-in abundance signals, not exact predictive expectations. field=clip(log((a1+.1)/(a0+.1)),+-log(4)); protected field=0. Apply log1p(expm1(V324)*exp(.1*field)).',
        controls='Fresh V324 and the exact matching query WT carrier.',
        caveat='Condition 1 remains Mab, never renamed/retrained as Gata4. All arms fixed before P2 evaluation. No target-guided support/seed/strength/gain/checkpoint selection.',
        P2_target_fit=False, P2_truth_opened=False, new_training=False,
        API_calls=0, submissions=0))
    print('PROTOCOL FROZEN', flush=True)


def export(path, x, coords, genes, method):
    assert not path.exists()
    assert x.shape == (3000, 500) and np.isfinite(x).all() and x.min() >= 0
    a = ad.AnnData(x.astype(np.float32),
                   obs=pd.DataFrame(index=[f'pred_{i:06d}' for i in range(len(x))]),
                   var=pd.DataFrame(index=genes))
    a.obsm['spatial_3D'] = coords.astype(np.float32)
    a.uns.update(method=method, evaluation_target='P2T3_Gata4',
                 learned_perturbation='Mab21l2', scope=C['scope'], P2_response_fit=False)
    a.write_h5ad(path, compression='gzip')


def infer():
    protocol = json.loads((REPORT / 'PROTOCOL_FROZEN.json').read_text())
    assert sha(__file__) == protocol['code_sha256'] and sha(CONFIG) == protocol['config_sha256']
    assert not (REPORT / 'PREDICTIONS_FROZEN.json').exists()
    ins = inputs()
    for r in protocol['inputs'].values():
        assert sha(r['path']) == r['sha256']
    accesses, denied = guard(ins.values())
    parent = ad.read_h5ad(ins['parent'])
    base = np.asarray(parent.X, np.float32)
    coords = np.asarray(parent.obsm['spatial_3D'], np.float32)
    genes = parent.var_names.to_numpy(str)
    protected = np.isin(genes, C['protected_genes'])
    a = ad.read_h5ad(ins['query_WT'], backed='r')
    try:
        all_coords = np.asarray(a.obsm['spatial_3D'], np.float32)
    finally:
        a.file.close()
    dist, nearest = cKDTree(all_coords).query(coords, k=2)
    assert dist[:, 0].max() == 0 and dist[:, 1].min() > 0
    carrier_rows = nearest[:, 0]
    qx, qc = source.read_rows(ins['query_WT'], carrier_rows, genes)
    assert np.array_equal(coords, qc)
    source.npz(RUN / 'query_carrier.npz', x=qx, coords=qc, genes=genes,
               carrier_rows=carrier_rows, protected=protected, parent=base)
    recs = [dict(name='V324_parent', path=str(ins['parent']), sha256=sha(ins['parent']), arm='retained_parent')]
    wt_path = RUN / 'WT_carrier.h5ad'
    export(wt_path, qx, qc, genes, 'V329_query_WT_control')
    recs.append(dict(name='WT_carrier', path=str(wt_path), sha256=sha(wt_path), arm='WT_control'))
    diagnostics = []
    torch.use_deterministic_algorithms(True)
    for rec in protocol['source_records']:
        seed = rec['seed']
        rep = load(ins[f'{seed}_representation'])
        ck = load(ins[f'{seed}_checkpoint'])
        gain = load(ins[f'{seed}_generation'])['gain']
        zq = (qx[:, rep['allowed']] - rep['pca_mean']) @ rep['pca_components'].T
        distances = cdist(zq, rep['centers'], 'sqeuclidean')
        states = distances.argmin(1)
        net = source.Generator(rep).to(C['device'])
        net.load_state_dict({k: torch.tensor(v, device=C['device']) for k, v in ck.items()})
        net.eval()
        ts = torch.tensor(states, dtype=torch.long, device=C['device'])
        cond0 = torch.zeros(len(qx), dtype=torch.long, device=C['device'])
        with torch.no_grad():
            wt_logits, wt_value, _, latent, _ = net(torch.tensor(qx, device=C['device']), ts, cond0, stochastic=False)
            ko_logits, ko_value, ko_sd = net.decode(latent, ts, 1-cond0)
        lg0, v0, lg1, v1, sd1, latent = [t.cpu().numpy() for t in (wt_logits, wt_value, ko_logits, ko_value, ko_sd, latent)]
        u = torch.quasirandom.SobolEngine(1000, scramble=True, seed=C['sampling_seed']).draw(len(qx)).numpy()
        gate, eps = u[:, :500], ndtri(u[:, 500:].clip(1e-6, 1-1e-6)).astype(np.float32)
        value = np.clip(v1 + sd1 * eps, .01, 12)
        switched = ((gate < 1/(1+np.exp(-lg1))) * value).astype(np.float32)
        switched = np.log1p(np.expm1(switched.astype(float)) * np.exp(gain)).astype(np.float32)
        switched[:, protected] = qx[:, protected]
        a0 = (1/(1+np.exp(-lg0.astype(float)))) * np.expm1(v0.astype(float))
        a1 = (1/(1+np.exp(-lg1.astype(float)))) * np.expm1(v1.astype(float)) * np.exp(gain.astype(float))
        field = np.clip(np.log((a1+C['response_pseudocount'])/(a0+C['response_pseudocount'])),
                        -np.log(C['response_clip_fold']), np.log(C['response_clip_fold']))
        field[:, protected] = 0
        residual = np.log1p(np.expm1(base.astype(float)) * np.exp(C['residual_strength']*field)).astype(np.float32)
        residual[:, protected] = base[:, protected]
        model_path = RUN / f'seed{seed}_inference.npz'
        source.npz(model_path, states=states, latent=latent, wt_logits=lg0, wt_value=v0,
                   ko_logits=lg1, ko_value=v1, ko_sd=sd1, gain=gain, gate=gate, eps=eps, field=field)
        recs.append(dict(name=f'seed{seed}_direct_P1', path=rec['path'], sha256=rec['sha256'], seed=seed, arm='direct_P1'))
        for name, x in [('query_condition_switch', switched), ('parent_response_residual', residual)]:
            path = RUN / f'seed{seed}_{name}.h5ad'
            export(path, x, qc, genes, f'V329_{name}_seed{seed}')
            recs.append(dict(name=f'seed{seed}_{name}', path=str(path), sha256=sha(path), seed=seed, arm=name,
                             inference_path=str(model_path), inference_sha256=sha(model_path)))
        diag = dict(seed=seed, query_state_counts=np.bincount(states, minlength=32).tolist(),
                    query_center_distance_median=float(np.median(np.sqrt(distances.min(1)))),
                    query_center_distance_p95=float(np.quantile(np.sqrt(distances.min(1)), .95)),
                    latent_abs_max=float(np.abs(latent).max()), field_abs_mean=float(np.abs(field[:, ~protected]).mean()),
                    clipped_field_fraction=float(np.mean(np.abs(field[:, ~protected]) >= np.log(C['response_clip_fold']))))
        diagnostics.append(diag)
        print('INFERRED', seed, diag, flush=True)
    put(REPORT / 'PREDICTIONS_FROZEN.json', dict(utc=utc(), records=recs, diagnostics=diagnostics,
        code_sha256=sha(__file__), config_sha256=sha(CONFIG), protocol_sha256=sha(REPORT/'PROTOCOL_FROZEN.json'),
        query_package_sha256=sha(RUN/'query_carrier.npz'), accessed_paths=sorted(set(accesses)), denied_tests=denied,
        new_H5AD=5, reused_predictions=3, new_fit=False, P2_truth_opened=False,
        guard_scope='Explicit H5AD and NPZ reader wrappers, not OS isolation. Query WT metadata opened; no author labels used.'))
    print('FROZEN', len(recs), 'predictions', flush=True)


def evaluate():
    frozen = json.loads((REPORT / 'PREDICTIONS_FROZEN.json').read_text())
    assert sha(__file__) == frozen['code_sha256'] and sha(CONFIG) == frozen['config_sha256']
    assert json.loads((REPORT / 'PREDICTION_AUDIT.json').read_text())['status'] == 'PASS'
    for rec in frozen['records']:
        assert sha(rec['path']) == rec['sha256']
    put(REPORT / 'EVALUATION_STARTED.json', dict(utc=utc(), frozen_sha256=sha(REPORT/'PREDICTIONS_FROZEN.json')))
    sys.path.insert(0, '/home/share/huadjyin/home/c-zhaochenyu/projects/JEAP_base/src')
    from embryo_jepa.p2_replay import load_context, primary_metrics, read_matrix, identity
    from embryo_jepa.p2_scoring import score
    ctx = load_context(CONTEXT)
    results = []
    for rec in frozen['records']:
        x, coords, _ = read_matrix(rec['path'], ctx.cohort['genes'], spatial=True, prediction=True)
        repeats = {}
        for label, prefix in [('KO2', ''), ('KO1_sensitivity', 'replicate_')]:
            raw = primary_metrics('T3', x, coords, ctx.arrays[prefix+'truth_x'], ctx.arrays[prefix+'truth_c'], ctx.arrays['reference_x'], 0)
            repeats[label] = dict(raw=raw, **score(raw, ctx.protocol['board']['anchors'], 'T3'))
        row = dict(candidate=rec, replicates=repeats)
        put(REPORT / (rec['name']+'_RESULT.json'), row)
        results.append(row)
        print('SCORE', rec['name'], {k: v['score'] for k, v in repeats.items()}, flush=True)
    scores = {r['candidate']['name']: {k: v['score'] for k, v in r['replicates'].items()} for r in results}
    seeds = [r['seed'] for r in records()]
    gate = {arm: all(scores[f'seed{s}_{arm}'][rep] > scores['V324_parent'][rep]
                     for s in seeds for rep in ['KO2', 'KO1_sensitivity']) for arm in C['arms']}
    put(REPORT / 'RESULTS.json', dict(scores=scores, arm_gates=gate, results=results,
        anchors=ctx.protocol['board']['anchors'], scorer_identity=identity(), protocol_id=ctx.receipt['protocol_id'],
        fresh_full_T3_scores=2*len(results), P2_target_fit=False, hidden_Ctnnb1_read=False,
        new_fit=False, API_calls=0, submissions=0, scope=C['scope']))
    print('EVALUATION COMPLETE', gate, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['prepare', 'infer', 'evaluate'])
    globals()[p.parse_args().stage]()
