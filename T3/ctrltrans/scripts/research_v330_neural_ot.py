"""WT-only OT/UOT coupling transports frozen neural response parameters."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import research_v328_p1_trainable_generator as source
import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import torch

ROOT = Path(__file__).resolve().parents[1]
CP = ROOT/'configs/research_v330_neural_ot_20261118.json'
C = json.loads(CP.read_text())
RUN, REPORT = ROOT/C['run'], ROOT/C['report']
PREVIOUS, SOURCE_REPORT = ROOT/C['previous_report'], ROOT/C['source_report']
CONTEXT = ROOT/C['context']
sha, put, load = source.sha, source.put, source.load


def utc():
    return datetime.now(timezone.utc).isoformat()


def source_records():
    fr = json.loads((SOURCE_REPORT/'PREDICTIONS_FROZEN.json').read_text())
    selected = json.loads((SOURCE_REPORT/'SELECTED.json').read_text())
    assert sha(ROOT/'scripts/research_v328_p1_trainable_generator.py') == fr['code_sha256']
    return [r for r in fr['records'] if r['name'] in selected['neural_names']]


def inputs():
    fr = json.loads((PREVIOUS/'PREDICTIONS_FROZEN.json').read_text())
    out = dict(source_train=ROOT/C['source_train'], query=ROOT/C['query_package'])
    for r in source_records():
        seed = r['seed']
        folder = Path(r['path']).parent
        for name, path in [('checkpoint', folder/f'checkpoint_{r["step"]}.npz'),
                           ('generation', folder/f'generation_{r["step"]}.npz'),
                           ('representation', folder/'representation.npz')]:
            out[f'{seed}_{name}'] = path
        base = next(p for p in fr['records'] if p['name'] == f'seed{seed}_query_condition_switch')
        out[f'{seed}_baseline'] = Path(base['path'])
        out[f'{seed}_cache'] = Path(base['inference_path'])
    return out


def guard(allowed):
    allowed = {Path(p).resolve() for p in allowed}
    accesses = []
    orig_h5, orig_np = ad.read_h5ad, np.load
    def check(path):
        p = Path(path).resolve()
        if p not in allowed and RUN not in p.parents:
            raise PermissionError('V330 data allowlist: '+str(p))
        accesses.append(str(p))
    def h5(path, *a, **kw):
        check(path)
        return orig_h5(path, *a, **kw)
    def np_load(path, *a, **kw):
        if isinstance(path, (str, Path)):
            check(path)
        return orig_np(path, *a, **kw)
    ad.read_h5ad, np.load = h5, np_load
    denied = []
    for p in [CONTEXT/'cohort.npz', ROOT/C['source_train'].replace('train.npz', 'validation.npz'),
              ROOT/C['source_train'].replace('train.npz', 'test.npz'), Path('/forbidden/Gata4_P2_truth.h5ad'),
              Path('/forbidden/Ctnnb1_hidden.h5ad'), Path('/forbidden/P2T2_truth.h5ad')]:
        try:
            check(p)
        except PermissionError:
            denied.append(str(p))
        else:
            raise AssertionError('Expected rejection')
    return accesses, denied


def prepare():
    RUN.mkdir(exist_ok=False)
    REPORT.mkdir(exist_ok=False)
    ins = inputs()
    protocol = dict(utc=utc(), config=C, code_sha256=sha(__file__), config_sha256=sha(CP),
        source_records=source_records(),
        inputs={k: dict(path=str(p), sha256=sha(p)) for k, p in ins.items()},
        source_access='Open existing P1 train container; decode ONLY WT_x and genes members, not KO_x. Frozen representation state arrays and trained weights are allowed. No P1 validation/test arrays.',
        anchors='Fixed random up to 16 P1 train WT cells per existing state; exact WT train state frequency divided equally among anchors within state. No author types or spatial coordinates in OT costs.',
        coupling='Query WT carrier 3000 by source WT anchors, squared distances in frozen source PCA32 divided by their positive median. a=uniform query, b=source WT state-frequency quadrature. No KO values in costs or marginals.',
        objective='Balanced: <C,T> + eps KL(T|a outer b) with exact a/b marginals. UOT: add rho KL(T1|a)+rho KL(T^T1|b); no exact-marginal assertion for UOT. Generalized KL includes -mass+reference_mass.',
        transfer='Encode each source WT anchor with WT condition, keep latent mean and state, decode WT/Mab. Donor delta=clamped KO logit/value minus clamped WT logit/value. Row-normalized T barycentrically maps these parameter deltas, not entire observed KO cells. Add to query WT decoder logit/value; clamp like original model, use frozen KO variance/gain and V329 common Sobol gate/epsilon.',
        mass='Balanced keeps original query slots. UOT normalizes its row masses and performs deterministic midpoint systematic resampling of query cells; donor response and latent identity follow the sampled query. Coordinates and protected gene values inherit sampled WT rows. Captured-mass weights are computational, not proved biological survival.',
        controls='uniform_response transfers b-weighted donor deltas without geometry and keeps original slots. wrong_unbalanced permutes donor response within each state (equal b), same T, row masses, output random numbers, variance/gain. WT_decoder_raw uses condition0 and WT sd, no gain. WT_decoder_gain_matched uses condition0 but the SAME KO variance/gain as baseline, isolating conditional logit/value changes from gain/noise.',
        exclusions='Protected gene columns copied exactly from query WT for every arm. This includes the same exclusion mask as V329. No Gata4-trained intervention condition.',
        freeze='Prepare, generate all twelve H5ADs plus two frozen V329 baselines, independent-formula audit, then and only then separately score both Gata4 cohorts. No target-guided seed/strength/entropy/mass/budget sweeps.',
        caveat=C['scope'], P2_target_fit=False, new_neural_fit=False, hidden_Ctnnb1_read=False,
        API_calls=0, submissions=0)
    put(REPORT/'PROTOCOL_FROZEN.json', protocol)
    print('PROTOCOL FROZEN', flush=True)


def solve(cost, a, b, unbalanced):
    device = C['device']
    c = torch.tensor(cost, dtype=torch.float64, device=device)
    la = torch.tensor(np.log(a), dtype=torch.float64, device=device)
    lb = torch.tensor(np.log(b), dtype=torch.float64, device=device)
    kernel = la[:, None]+lb[None, :]-c/C['entropy']
    u, v = torch.zeros_like(la), torch.zeros_like(lb)
    tau = C['marginal_penalty']/(C['marginal_penalty']+C['entropy']) if unbalanced else 1.
    history = []
    for step in range(1, C['ot_max_iter']+1):
        old_u, old_v = u, v
        u = tau*(la-torch.logsumexp(kernel+v[None, :], dim=1))
        v = tau*(lb-torch.logsumexp(kernel+u[:, None], dim=0))
        if step % 10 == 0:
            # Balanced duals have an arbitrary shared gauge; marginal error is
            # the appropriate primal stopping rule there.
            plan = (kernel+u[:, None]+v[None, :]).exp()
            marginal = max(float((plan.sum(1)-la.exp()).abs().max().cpu()),
                           float((plan.sum(0)-lb.exp()).abs().max().cpu()))
            fixed = max(float((u-old_u).abs().max().cpu()), float((v-old_v).abs().max().cpu()))
            history.append(dict(step=step, marginal_max_error=marginal, dual_fixed_point_step=fixed))
            if (fixed if unbalanced else marginal) < C['ot_tolerance']:
                break
    plan = (kernel+u[:, None]+v[None, :]).exp().cpu().numpy()
    assert step < C['ot_max_iter'], 'OT budget exhausted before predeclared tolerance'
    if not unbalanced:
        assert max(abs(plan.sum(1)-a).max(), abs(plan.sum(0)-b).max()) < C['ot_tolerance']
    assert np.isfinite(plan).all() and plan.min() >= 0 and plan.sum(1).min() > 0
    return plan, dict(unbalanced=unbalanced, iterations=step, trace=history,
                      total_mass=float(plan.sum()), dual_u=u.cpu().numpy(), dual_v=v.cpu().numpy())


def export(path, x, coords, genes, method):
    assert not path.exists()
    assert x.shape == (3000, 500) and np.isfinite(x).all() and x.min() >= 0
    a = ad.AnnData(x.astype(np.float32),
        obs=pd.DataFrame(index=[f'pred_{i:06d}' for i in range(len(x))]), var=pd.DataFrame(index=genes))
    a.obsm['spatial_3D'] = coords.astype(np.float32)
    a.uns.update(method=method, evaluation_target='P2T3_Gata4', learned_perturbation='Mab21l2',
                 P2_response_fit=False, scope=C['scope'])
    a.write_h5ad(path, compression='gzip')


def emit(logit, value, sd, gain, cache, qx, protected, take):
    lg = np.clip(logit[take], -14, 14).astype(np.float32)
    val = np.clip(value[take], .05, 12).astype(np.float32)
    # Match V329 float32 gate/value operations and float64 canonical gain.
    raw = ((cache['gate'] < 1/(1+np.exp(-lg))) * np.clip(val+sd*cache['eps'], .01, 12)).astype(np.float32)
    x = np.log1p(np.expm1(raw.astype(float))*np.exp(gain)).astype(np.float32)
    x[:, protected] = qx[take][:, protected]
    return x


def infer():
    protocol = json.loads((REPORT/'PROTOCOL_FROZEN.json').read_text())
    assert sha(__file__) == protocol['code_sha256'] and sha(CP) == protocol['config_sha256']
    assert not (REPORT/'PREDICTIONS_FROZEN.json').exists()
    ins = inputs()
    for r in protocol['inputs'].values():
        assert sha(r['path']) == r['sha256']
    accesses, denied = guard(ins.values())
    with np.load(ins['source_train'], allow_pickle=False) as z:
        wx, genes = z['WT_x'], z['genes']
    with np.load(ins['query'], allow_pickle=False) as z:
        qx, coords, protected, qgenes = [z[k] for k in ['x', 'coords', 'protected', 'genes']]
    assert np.array_equal(genes, qgenes)
    first_seed = protocol['source_records'][0]['seed']
    rep = load(ins[f'{first_seed}_representation'])
    rng = np.random.default_rng(C['anchor_seed'])
    anchor_rows = np.concatenate([rng.choice(np.flatnonzero(rep['wstate'] == s),
                                min(C['anchors_per_state'], int(np.sum(rep['wstate'] == s))), replace=False)
                                for s in range(32)])
    ast = rep['wstate'][anchor_rows]
    b = np.bincount(rep['wstate'], minlength=32)[ast].astype(float)/len(wx)/np.bincount(ast, minlength=32)[ast]
    assert abs(b.sum()-1) < 1e-12
    ax = wx[anchor_rows]
    qproj = (qx[:, rep['allowed']]-rep['pca_mean'])@rep['pca_components'].T
    aproj = (ax[:, rep['allowed']]-rep['pca_mean'])@rep['pca_components'].T
    cost = cdist(qproj, aproj, 'sqeuclidean')
    scale = float(np.median(cost[cost > 0]))
    cost /= scale
    a = np.full(len(qx), 1/len(qx))
    plans, solver_meta = {}, {}
    torch.use_deterministic_algorithms(True)
    for mode in ['balanced', 'unbalanced']:
        plan, meta = solve(cost, a, b, mode == 'unbalanced')
        source.npz(RUN/(mode+'_coupling.npz'), plan=plan, cost=cost, a=a, b=b,
                   dual_u=meta.pop('dual_u'), dual_v=meta.pop('dual_v'))
        plans[mode], solver_meta[mode] = plan, meta
        print('COUPLED', mode, meta['iterations'], meta['total_mass'], flush=True)
    permutation = np.arange(len(ast))
    rng = np.random.default_rng(C['wrong_response_seed'])
    for state in range(32):
        ids = np.flatnonzero(ast == state)
        permutation[ids] = rng.permutation(ids)
    assert np.array_equal(b, b[permutation])
    uot_mass = plans['unbalanced'].sum(1)
    weight = uot_mass/uot_mass.sum()
    take_uot = np.searchsorted(np.cumsum(weight), (np.arange(len(qx))+.5)/len(qx)).clip(0, len(qx)-1)
    source.npz(RUN/'WT_inputs.npz', query_x=qx, query_coords=coords, protected=protected, genes=genes,
               anchor_x=ax, anchor_states=ast, anchor_rows=anchor_rows, permutation=permutation,
               take_uot=take_uot, cost_scale=np.array(scale))
    recs = []
    for r in protocol['source_records']:
        seed = r['seed']
        rep2 = load(ins[f'{seed}_representation'])
        for key in ['pca_mean', 'pca_components', 'centers', 'wstate', 'allowed']:
            assert np.array_equal(rep[key], rep2[key])
        ck = load(ins[f'{seed}_checkpoint'])
        cache = load(ins[f'{seed}_cache'])
        with np.load(ins[f'{seed}_generation'], allow_pickle=False) as z:
            gain = z['gain']
        net = source.Generator(rep2).to(C['device'])
        net.load_state_dict({k: torch.tensor(v, device=C['device']) for k, v in ck.items()})
        net.eval()
        ts = torch.tensor(ast, dtype=torch.long, device=C['device'])
        cond = torch.zeros(len(ax), dtype=torch.long, device=C['device'])
        with torch.no_grad():
            al0, av0, _, latent, _ = net(torch.tensor(ax, device=C['device']), ts, cond, stochastic=False)
            al1, av1, _ = net.decode(latent, ts, 1-cond)
        al0, av0, al1, av1, latent = [v.cpu().numpy() for v in [al0, av0, al1, av1, latent]]
        delta = np.c_[al1.astype(float)-al0, av1.astype(float)-av0]
        transfer = {mode: plans[mode]@delta/plans[mode].sum(1)[:, None] for mode in plans}
        transfer['wrong_unbalanced'] = plans['unbalanced']@delta[permutation]/uot_mass[:, None]
        transfer['uniform'] = np.broadcast_to(b@delta, (len(qx), 1000)).copy()
        modelpath = RUN/f'seed{seed}_response.npz'
        source.npz(modelpath, anchor_latent=latent, anchor_WT_logits=al0, anchor_WT_value=av0,
                   anchor_KO_logits=al1, anchor_KO_value=av1, delta=delta,
                   **{key+'_transfer': value for key, value in transfer.items()})
        baseline = dict(name=f'seed{seed}_V329', seed=seed, arm='V329', path=str(ins[f'{seed}_baseline']),
                        sha256=sha(ins[f'{seed}_baseline']))
        recs.append(baseline)
        for arm in C['arms']:
            take = np.arange(len(qx))
            lg, val = cache['wt_logits'].astype(float), cache['wt_value'].astype(float)
            sd, arm_gain = cache['ko_sd'], gain
            if arm.endswith('_response'):
                key = arm[:-len('_response')]
                d = transfer[key]
                lg, val = lg+d[:, :500], val+d[:, 500:]
                if 'unbalanced' in key:
                    take = take_uot
            elif arm == 'WT_decoder_raw':
                sd = np.exp(np.clip(ck['log_sd'][0], -2, 1.5))
                arm_gain = np.zeros_like(gain)
            elif arm != 'WT_decoder_gain_matched':
                raise ValueError(arm)
            x = emit(lg, val, sd, arm_gain, cache, qx, protected, take)
            path = RUN/f'seed{seed}_{arm}.h5ad'
            export(path, x, coords[take], genes, f'V330_{arm}_seed{seed}')
            recs.append(dict(name=f'seed{seed}_{arm}', seed=seed, arm=arm, path=str(path), sha256=sha(path)))
            print('EMITTED', recs[-1]['name'], flush=True)
    put(REPORT/'PREDICTIONS_FROZEN.json', dict(utc=utc(), records=recs, code_sha256=sha(__file__),
        config_sha256=sha(CP), protocol_sha256=sha(REPORT/'PROTOCOL_FROZEN.json'),
        numerical_artifacts={str(p): sha(p) for p in RUN.glob('*.npz')}, solvers=solver_meta,
        accessed_paths=sorted(set(accesses)), denied_tests=denied,
        source_train_members_decoded=['WT_x', 'genes'], P2_target_opened=False, new_fit=False,
        new_H5AD=12, reused_H5AD=2, UOT_effective_query_cells=float(1/np.sum(weight**2)),
        UOT_unique_resampled_query_cells=int(len(np.unique(take_uot))),
        scope='Application reader allowlist, not OS isolation. Original P1 train container opened, KO_x member not decoded. No P1 held/P2 target response in construction.'))
    print('FROZEN', len(recs), flush=True)


def evaluate():
    frozen = json.loads((REPORT/'PREDICTIONS_FROZEN.json').read_text())
    assert sha(__file__) == frozen['code_sha256'] and sha(CP) == frozen['config_sha256']
    assert json.loads((REPORT/'PREDICTION_AUDIT.json').read_text())['status'] == 'PASS'
    for r in frozen['records']:
        assert sha(r['path']) == r['sha256']
    put(REPORT/'EVALUATION_STARTED.json', dict(utc=utc(), frozen_sha256=sha(REPORT/'PREDICTIONS_FROZEN.json')))
    sys.path.insert(0, '/home/share/huadjyin/home/c-zhaochenyu/projects/JEAP_base/src')
    from embryo_jepa.p2_replay import load_context, primary_metrics, read_matrix, identity
    from embryo_jepa.p2_scoring import score
    ctx = load_context(CONTEXT)
    results = []
    for r in frozen['records']:
        x, coords, _ = read_matrix(r['path'], ctx.cohort['genes'], spatial=True, prediction=True)
        replicates = {}
        for label, prefix in [('KO2', ''), ('KO1_sensitivity', 'replicate_')]:
            raw = primary_metrics('T3', x, coords, ctx.arrays[prefix+'truth_x'], ctx.arrays[prefix+'truth_c'], ctx.arrays['reference_x'], 0)
            replicates[label] = dict(raw=raw, **score(raw, ctx.protocol['board']['anchors'], 'T3'))
        row = dict(candidate=r, replicates=replicates)
        put(REPORT/(r['name']+'_RESULT.json'), row)
        results.append(row)
        print('SCORE', r['name'], {k: v['score'] for k, v in replicates.items()}, flush=True)
    scores = {r['candidate']['name']: {k: v['score'] for k, v in r['replicates'].items()} for r in results}
    gates = {}
    seeds = [r['seed'] for r in source_records()]
    for arm in ['balanced_response', 'unbalanced_response']:
        control = ['V329', 'uniform_response']+(['wrong_unbalanced_response'] if arm.startswith('unbalanced') else [])
        gates[arm] = all(scores[f'seed{s}_{arm}'][rep] > max(scores[f'seed{s}_{other}'][rep] for other in control)
                         for s in seeds for rep in ['KO2', 'KO1_sensitivity'])
    put(REPORT/'RESULTS.json', dict(scores=scores, results=results, transport_gates=gates,
        anchors=ctx.protocol['board']['anchors'], scorer_identity=identity(), protocol_id=ctx.receipt['protocol_id'],
        fresh_full_T3_scores=2*len(results), P2_target_fit=False, hidden_Ctnnb1_read=False,
        new_fit=False, API_calls=0, submissions=0, scope=C['scope']))
    print('EVALUATION COMPLETE', gates, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['prepare', 'infer', 'evaluate'])
    globals()[p.parse_args().stage]()
