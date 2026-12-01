"""Bounded, offline red-team evidence. Never import generation/data loaders.

Run with the existing nicheflow Python and -B. Only the four user-authorized
paths may be written. Production pure functions are AST-extracted, and all
numeric fixtures have <=48 cells and 256 genes. No scoring cache is opened.
"""
import os
import sys
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
sys.dont_write_bytecode = True
import ast
import contextlib
import datetime
import hashlib
import io
import json
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import scipy
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
import sklearn
from sklearn.decomposition import PCA

Y = Path('/home/share/huadjyin/home/c-zhaochenyu/yulu')
ROOT = Y / 'T1_V10_ALPHA_D3_80_SPRINT'
V7 = Y / 't1_v7_full_forward_breakthrough'
V8 = Y / 't1_v8_final_performance_sprint'
SNAPSHOT = Y / 't1_round1/t1exec/metric_snapshot.py'
EVALUATOR = V7 / 'src/evaluation/__init__.py'
SESSION = Y / 't1_alpha_d3_h4_official_20261123/official/session_20261123T063804_853901Z'
ALLOWED = {str((ROOT / s).resolve()) for s in (
    'src/metric_redteam.py', 'evidence/METRIC_REDTEAM.json',
    'evidence/RULES_AGENT_COMPLIANCE.md', 'logs/metric_redteam.log')}


def audit_boundary(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        p = Path(os.fsdecode(args[0])).resolve()
        mode, flags = args[1:3]
        writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (
            isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)))
        if writing and str(p) not in ALLOWED:
            raise PermissionError(f'redteam write boundary: {p}')
        if p.name == 'numeric.lock' or p.suffix in ('.npz', '.h5ad', '.h5', '.hdf5'):
            raise PermissionError(f'no numeric lock or expression/cache asset opens: {p}')
    if event in ('socket.connect', 'subprocess.Popen', 'os.system'):
        raise PermissionError('offline redteam: no network/subprocess')


sys.addaudithook(audit_boundary)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text())


class PublicText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style'):
            self.skip += 1
        if tag in ('p', 'div', 'li', 'h1', 'h2', 'h3', 'h4', 'br', 'tr'):
            self.parts.append('\n')

    def handle_endtag(self, tag):
        if tag in ('script', 'style'):
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)

    def lines(self):
        return [s for line in ''.join(self.parts).splitlines() if (s := ' '.join(line.split()))]


def extract(path, names, ns):
    """Execute only selected pure definitions; no production top-level imports."""
    tree = ast.parse(Path(path).read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), ns)
    return ns


def source_ref(path, function=None, needle=None):
    p = Path(path)
    text = p.read_text()
    if function:
        line = next(n.lineno for n in ast.walk(ast.parse(text))
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == function)
    elif needle:
        line = next(i for i, s in enumerate(text.splitlines(), 1) if needle in s)
    else:
        line = 1
    return {'path': str(p), 'line': line, 'sha256': sha(p)}


def public_evidence():
    result = {}
    for name in ('rules', 'evaluation'):
        p = ROOT / f'evidence/{name}.public.txt'
        parser = PublicText()
        parser.feed(p.read_text())
        lines = parser.lines()
        fetch = read_json(ROOT / f'evidence/{name}.fetch.json')
        result[name] = {'path': str(p), 'sha256': sha(p), 'fetch': fetch,
                        'fetch_hash_matches': fetch['SHA256'] == sha(p),
                        'parser': 'stdlib HTMLParser; scripts/styles excluded', 'visible_lines': lines}
    visible = '\n'.join(result['evaluation']['visible_lines'])
    result['evaluation']['metric_parameter_evidence'] = {
        term: term.lower() in visible.lower() for term in ('20000', '20,000', 'variogram', 'MMD', 'partial', 'PCA')}
    return result


def metrics():
    names = ['to_dense', 'pseudobulk', '_ranks', 'de_genes', '_signed_overlap',
             'de_score', 'de_direction', 'mmd_unbiased', 'variogram_score', 'skill']
    snap = extract(SNAPSHOT, names, {'np': np, 'sparse': sparse, 'MIN_LFC': .25})
    frozen_core = extract(V7 / 'src/evaluation/_metric_core.py',
                          ['to_dense', 'pseudobulk', '_ranks', 'de_direction'], {'np': np, 'sparse': sparse})
    rng = np.random.default_rng(90123)
    genes = 256
    ref = rng.gamma(3, .6, (44, genes))
    effect = .45 * np.sin(np.arange(genes) / 9)
    truth = np.maximum(rng.gamma(3, .6, (40, genes)) + effect, 0)
    pred = np.maximum(rng.gamma(3, .6, (48, genes)) + effect * .8, 0)
    n_mmd, n_css, n_pc, seed = 24, 20, 12, 1
    pca = PCA(n_components=n_pc, random_state=0).fit(truth)
    zt = pca.transform(truth)
    rm, tm = ref.mean(0), truth.mean(0)
    up, dn, _ = snap['de_genes'](truth, ref)
    chance = max(snap['_signed_overlap'](rm, up, dn)[0], snap['_signed_overlap'](-rm, up, dn)[0])
    assert len(up) + len(dn) > 0 and chance < 1
    # Reproduce frozen target protocol at a SMALL reference prediction n=48.
    # Production uses n=3000, MMD=2000, CSS=1500, PCA=30; not executed here.
    r = np.random.default_rng(seed)
    ar = r.choice(len(pred), n_mmd, False)
    br = r.choice(len(truth), n_mmd, False)
    b = zt[br]
    d = cdist(b, b, 'sqeuclidean')
    gamma = 1 / (np.median(d[d > 0]) + 1e-9)
    scales = (.25, .5, 1, 2, 4)
    bb = []
    for scale in scales:
        k = np.exp(-gamma * scale * d)
        np.fill_diagonal(k, 0)
        bb.append(k.sum() / (len(b) * (len(b) - 1)))
    r = np.random.default_rng(seed)
    cr = r.choice(len(pred), n_css, False)
    ct = r.choice(len(truth), n_css, False)
    i, j = r.integers(0, genes, 20000), r.integers(0, genes, 20000)
    keep = i != j
    i, j = i[keep], j[keep]
    vb = np.sqrt(np.abs(truth[np.ix_(ct, i)] - truth[np.ix_(ct, j)])).mean(0)
    stats = dict(rm=rm, tm=tm, up=up, dn=dn, chance=chance, comps=pca.components_, mean=pca.mean_)
    target = dict(ar=ar, br=br, b=b, gamma=gamma, bb=np.array(bb), cr=cr, ct=ct, i=i, j=j, vb=vb)
    stats.update({f's{seed}_{k}': v for k, v in target.items()})

    def small_validated(a, g):
        a = np.asarray(a)
        assert a.ndim == 2 and a.shape[1] == g and 2 <= len(a) <= 48
        assert np.isfinite(a).all() and (a >= 0).all()
        return a

    def small_indices(n, s, mmd_budget=24, css_budget=20):
        return (np.random.default_rng(s).choice(n, min(mmd_budget, n), False),
                np.random.default_rng(s).choice(n, min(css_budget, n), False))

    ns = extract(EVALUATOR, ['ResearchScorer'], {
        'np': np, 'cdist': cdist, 'CORE': SimpleNamespace(**frozen_core),
        '_validated': small_validated, 'prediction_indices': small_indices})
    scorer = ns['ResearchScorer'](stats, 'SYNTHETIC', mmd_budget=n_mmd, css_budget=n_css)
    frozen = scorer.score(pred, scorer.project(pred), seed)
    css = snap['variogram_score'](pred, truth, n_pairs=20000, n_cells=n_css, p=.5, seed=seed)
    mmd = snap['mmd_unbiased'](pred, truth, n=n_mmd, n_pc=n_pc, seed=seed)
    dcs = snap['de_direction'](pred, truth, ref)
    des = snap['de_score'](pred, truth, ref)['score']
    rp, rt, rr = (rankdata(v) for v in (pred.mean(0)-rm, tm-rm, rm))
    control = np.c_[np.ones(genes), rr]
    residuals = [v-control @ np.linalg.lstsq(control, v, rcond=None)[0] for v in (rp, rt)]
    independent_dcs = np.corrcoef(residuals)[0, 1]
    expected = dict(DES=float(des), DCS=float(dcs), MMD=float(mmd), CSS=float(css))
    errors = {k: abs(expected[k] - frozen['raw'][k]) for k in expected}
    assert max(errors.values()) < 1e-12
    assert abs(dcs-independent_dcs) < 1e-12
    # Subsetting prediction changes the snapshot's target RNG stream; frozen
    # scorer intentionally keeps the reference stream fixed.
    fewer = pred[:-1]
    frozen_fewer = scorer.score(fewer, scorer.project(fewer), seed)['raw']
    snapshot_fewer = {
        'CSS': snap['variogram_score'](fewer, truth, n_cells=n_css, seed=seed),
        'MMD': snap['mmd_unbiased'](fewer, truth, n=n_mmd, n_pc=n_pc, seed=seed)}
    r = np.random.default_rng(seed)
    r.choice(len(fewer), n_css, False)
    ct2 = r.choice(len(truth), n_css, False)
    i2, j2 = r.integers(0, genes, 20000), r.integers(0, genes, 20000)
    k2 = i2 != j2
    identical_mmd = snap['mmd_unbiased'](truth, truth, n=40, n_pc=n_pc, seed=seed)
    assert identical_mmd < 0  # A valid finite-sample U-statistic may be negative.
    return {
        'fixture': {'prediction': list(pred.shape), 'truth': list(truth.shape), 'reference': list(ref.shape),
                    'seed': seed, 'MMD_cells': n_mmd, 'CSS_cells': n_css, 'PCA_rank': n_pc},
        'adaptation': 'Actual AST-extracted ResearchScorer methods; ONLY row-count validation and prediction-index budgets replaced for <=48 synthetic cells. Same target stats for both paths. No load/cache calls.',
        'snapshot_raw': expected, 'frozen_raw': frozen['raw'], 'abs_errors': errors,
        'DCS_residual_rank_correlation': float(independent_dcs),
        'DCS_unchanged': snap['de_direction'](ref, truth, ref),
        'DCS_reference_scaled_099': snap['de_direction'](.99*ref, truth, ref),
        'CSS_p': .5, 'CSS_pair_draws': 20000, 'CSS_pairs_retained': len(i),
        'CSS_pairs_drop_self_not_resample': True,
        'CSS_unique_unordered_pairs': len(set(zip(np.minimum(i, j).tolist(), np.maximum(i, j).tolist()))),
        'MMD_scales_gamma_multipliers': list(scales), 'MMD_bandwidth_note': 'Scales multiply gamma=1/median(target squared distance); sigma scales are inverse square roots, NOT the same numbers.',
        'MMD_components': frozen['MMD_components'], 'MMD_identical_population_raw_U': identical_mmd,
        'changed_n_47': {'frozen_raw': frozen_fewer, 'sequential_snapshot': snapshot_fewer,
                         'CSS_abs_gap': abs(frozen_fewer['CSS']-snapshot_fewer['CSS']),
                         'MMD_abs_gap': abs(frozen_fewer['MMD']-snapshot_fewer['MMD']),
                         'CSS_target_indices_same': bool(np.array_equal(ct, ct2)),
                         'CSS_pair_arrays_same': bool(np.array_equal(i, i2[k2]) and np.array_equal(j, j2[k2]))},
        'production_protocol': {'PCA_rank': 30, 'MMD_cells': 2000, 'CSS_cells': 1500,
                                'CSS_draws': 20000, 'CSS_p': .5, 'frozen_target_reference_n': 3000},
        'limits': 'Formula reconciliation only; no official parity certification. Small-fixture DE sets use Wilcoxon+BH in both paths; historical cache uses effect-size threshold only, a separate known approximation.'}


def packet_repro():
    """Execute actual packet with in-memory file/path/storage stubs."""
    storage, metadata = {}, {}

    class Sink(io.BytesIO):
        def __init__(self, key):
            super().__init__()
            self.key = key
        def close(self):
            if not self.closed:
                storage[self.key] = self.getvalue()
            super().close()

    class MemPath:
        def __init__(self, key='memory'):
            self.key = str(key)
        def __truediv__(self, s):
            return MemPath(self.key+'/'+s)
        @property
        def parent(self):
            return self
        def mkdir(self, **kw):
            pass
        def open(self, mode):
            assert mode == 'xb'
            return Sink(self.key)
        def with_suffix(self, suffix):
            return MemPath(self.key.rsplit('.', 1)[0]+suffix)

    ns_core = extract(V8/'src/core.py', ['canonical'], {'np': np})
    core = SimpleNamespace(canonical=ns_core['canonical'], integrity=lambda p, ids: {'synthetic_shape': list(p.shape)},
                           WINDOWS={'H2': {'origin': 9.5}})
    ns = extract(ROOT/'src/common.py', ['packet'], {
        'np': np, 'core': core, 'ROOT': MemPath(), 'digest': lambda a: hashlib.sha256(a.tobytes()).hexdigest(),
        'sha': lambda p: hashlib.sha256(storage[p.key]).hexdigest(), 'now': lambda: 'SYNTHETIC',
        'save': lambda p, z: metadata.update({p.key: z})})
    ids = np.array([f'donor_{47-k:02d}' for k in range(48)])
    rows = np.arange(48)
    pred = np.repeat(rows[:, None], 256, axis=1).astype('f4')
    ns['packet']('H2', 'SYNTHETIC', pred, rows, {'ids': ids, 'binding': 'MEMORY_ONLY'}, {})
    with np.load(io.BytesIO(next(iter(storage.values()))), allow_pickle=False) as z:
        mismatches = int(np.sum(z['prediction'][:, 0] != z['rows']))
        result = {'input_shape': list(pred.shape), 'mismatched_prediction_donor_rows': mismatches,
                  'stored_first_row_id': str(z['ids'][0]), 'stored_first_row_source_index': int(z['rows'][0]),
                  'stored_first_row_prediction_marker': float(z['prediction'][0, 0]),
                  'expected_marker': float(z['rows'][0]),
                  'adaptation': 'Actual packet function, np.savez_compressed -> BytesIO; core.integrity/sha/path/save stubs only. No disk artifact or expression read.'}
    assert mismatches == 48
    return result


def module_tests():
    ns = extract(ROOT/'src/gene_module_variogram.py', ['apply'], {
        'np': np, 'core': SimpleNamespace(parent_of=lambda s: s.split(':')[0])})
    apply = ns['apply']
    rng = np.random.default_rng(6655)
    counts = rng.lognormal(1, 1.5, (48, 256))
    counts[rng.random(counts.shape)<.40] = 0
    counts *= 10000/counts.sum(1)[:, None]
    p = np.log1p(counts).astype('f4')
    labels = np.array(['A:one']*20+['A:two']*20+['B:rare']*4+['C:rare']*4)
    f = np.arange(128)
    blocks = []
    for group in ('A', 'B', 'C'):
        for module in range(4):
            ff = np.arange(32*module, 32*(module+1))
            basis = np.linalg.qr(rng.normal(size=(32, 2)))[0].T
            blocks.append(dict(parent=group, module=module, features=ff, mu=p[:, ff].mean(0).astype(float),
                               sd=np.maximum(p[:, ff].std(0), .2), basis=basis,
                               transport=np.diag([1.12, .88]), ratio=np.linspace(.90, 1.11, len(ff)),
                               mean_gain=np.linspace(.99, 1.01, len(ff))))
    model = dict(features=f, blocks=blocks)

    def residuals(out):
        old, new = np.expm1(p.astype(float)), np.expm1(out.astype(float))
        return {'zero_support_equal': bool(np.array_equal(p==0, out==0)),
                'finite_nonnegative': bool(np.isfinite(out).all() and (out>=0).all()),
                'D3_outside_extra_panel_bitwise_equal': bool(np.array_equal(p[:, 128:], out[:, 128:])),
                'extra_panel_mass_max_abs_error': float(np.max(abs(new[:, f].sum(1)-old[:, f].sum(1)))),
                'full_CP10K_max_abs_error': float(np.max(abs(new.sum(1)-10000))),
                'global_logmean_drift_L2_float64': float(np.linalg.norm(out.astype(float).mean(0)-p.astype(float).mean(0))),
                'fine_state_logmean_drift_L2': {s: float(np.linalg.norm(out[labels==s].astype(float).mean(0)-p[labels==s].astype(float).mean(0))) for s in sorted(set(labels))},
                'L2_difference_from_baseline': float(np.linalg.norm(out.astype(float)-p))}

    result, outputs = {}, {}
    for variant in ('BLOCK_COV', 'MODULE_VAR', 'SHUFFLED_MODULE', 'SHUFFLED_STATE', 'ABUNDANCE_ONLY'):
        out, trace = apply(p, labels, model, variant)
        outputs[variant] = out
        result[variant] = dict(measurements=residuals(out), trace=trace)
        assert result[variant]['measurements']['zero_support_equal']
        assert result[variant]['measurements']['D3_outside_extra_panel_bitwise_equal']
        assert result[variant]['measurements']['full_CP10K_max_abs_error'] < .01
    # Track the actual RNG permutation: membership is unchanged in EVERY block.
    r = np.random.default_rng(752)
    same_sets = [bool(np.array_equal(np.sort(b['features'][r.permutation(len(b['features']))]),
                                    np.sort(b['features']))) for b in blocks]
    result['negative_control'] = {
        'unchanged_module_gene_sets': sum(same_sets), 'blocks': len(blocks),
        'shuffle_changes_gene_to_parameter_alignment': True,
        'SHUFFLED_MODULE_vs_BLOCK_COV_L2': float(np.linalg.norm(outputs['SHUFFLED_MODULE'].astype(float)-outputs['BLOCK_COV'])),
        'one_parent_SHUFFLED_STATE_is_identity_mapping': bool(np.roll(['A'], 1)[0] == 'A'),
        'conclusion': 'SHUFFLED_MODULE is a within-block gene/parameter permutation, not a randomized module-membership control. SHUFFLED_STATE uses a deterministic cyclic parent map; with one parent it is not a negative control.'}
    cd = ROOT/'src/constrained_dependency.py'
    if cd.exists():
        c = extract(cd, ['copula', 'balance', 'moment_selection'], {
            'np': np, 'M': SimpleNamespace(apply=apply), 'core': SimpleNamespace(canonical=lambda rows, ids: np.asarray(rows)[np.argsort(ids[rows], kind='stable')])})
        for name in ('copula', 'balance'):
            out, trace = c[name](p, labels, model)
            result['round2_'+name] = dict(measurements=residuals(out), trace=trace)
            assert result['round2_'+name]['measurements']['zero_support_equal']
            assert result['round2_'+name]['measurements']['full_CP10K_max_abs_error'] < .01
        # Test selection on 48 source cells, quota 20: >=90% original top-k.
        u = dict(labels=np.zeros(48, int), wf=np.linspace(1, 0, 48), ids=np.array([f'c{k:02d}' for k in range(48)]))
        selected = c['moment_selection'](u, np.array([20]), rng.normal(size=(48, 16)))
        result['round2_moment_selection'] = {'cells': len(selected), 'unique': len(set(selected)),
            'original_top20_retained': len(set(selected)&set(range(20))),
            'all_inside_top40': bool(np.all(selected<40))}
        assert len(selected) == len(set(selected)) == 20
        assert result['round2_moment_selection']['original_top20_retained'] >= 18
    return result


def official_and_h4():
    champion = read_json(ROOT/'champion/RESULT.json')
    seal = read_json(ROOT/'champion/GENERATION_SEAL.json')
    raw = read_json(SESSION/'request_0012.json')
    quota = read_json(SESSION/'request_0015.json')
    me = read_json(SESSION/'request_0014.json')
    body = raw['body']
    names = {'DES': 'de_score', 'DCS': 'de_direction', 'MMD': 'mmd_u', 'CSS': 'variogram'}
    score_match = all(champion['official_scores'][k] == body['metrics'][v] for k, v in names.items())
    assert score_match and champion['official_scores']['headline'] == body['headline']
    assert champion['submission_id'] == body['id']
    assert champion['prediction_SHA'] == body['sha256'] == seal['h5ad_SHA256']
    assert champion['matrix_SHA'] == seal['matrix_SHA']
    usage = quota['body']['official_per_board']['T1:test']
    assert usage == {'used': 2, 'limit': 2}
    alpha = np.array([np.nan if x is None else x for x in seal['alpha_parent']])
    z = np.array(seal['alpha_z'])
    source = np.array(seal['parent_source'])
    predicted = np.array(seal['parent_prediction'])
    missing = [dict(parent=seal['parent_order'][k], alpha=None, z=float(z[k]),
                    source_share=float(source[k]), prediction_share=float(predicted[k]),
                    quota=int(sum(q for n, q in zip(seal['state_names'], seal['quotas']) if n=='Macrophage')))
               for k in np.flatnonzero(~np.isfinite(alpha))]
    actual_round2 = {}
    for name in ('BALANCED_BLOCK', 'MARGINAL_COPULA'):
        p = ROOT/f'experiments/H2/{name}.json'
        if p.exists():
            d = read_json(p)
            actual_round2[name] = {'path': str(p), 'sha256': sha(p), 'trace': d['trace'],
                                  'evidence_class': d.get('evidence_class'),
                                  'input_matrices_opened': False}
    return {'receipt': {'path': str(SESSION/'request_0012.json'), 'sha256': sha(SESSION/'request_0012.json'),
                         'utc': raw['utc'], 'status': body['status'], 'submission_id': body['id'],
                         'board': body['bundle_key'], 'team': body['team'], 'scores': champion['official_scores'],
                         'score_and_file_matrix_hash_fields_match': score_match,
                         'prediction_file_rehashed': False, 'matrix_readback_repeated': False},
            'quota_receipt': {'path': str(SESSION/'request_0015.json'), 'sha256': sha(SESSION/'request_0015.json'),
                              'utc': quota['utc'], 'board_usage': usage,
                              'validation_locked': quota['body']['validation_locked'],
                              'track_recorded': me['body']['track'], 'historical_not_live_query': True,
                              'semantics': 'P3 per-board whole-phase quota, NOT daily renewal despite daily field name'},
            'H4': {'origin': seal['origin'], 'target': seal['target'], 'D3_bindings': seal['D3']['bindings'],
                   'inherited_warning': seal['inherited_H4_alpha_warning'],
                   'unsupported_alpha_after_NaN_to_zero_zscore': missing,
                   'all_alpha_values': seal['alpha_parent'],
                   'E14_5_prior_disclosure': read_json(ROOT/'manifests/CHAMPION_PROVENANCE.json')['source_admission'],
                   'risk': 'This is not strictly all-inputs<=10.5: inherited external E14.5 endpoint prior. Public rules permit stages >13.5 conditionally on disclosure/licence. No new external expression opened. No opt-in admission receipt audited here; source contract metadata alone is not official opt-in proof.'},
            'round2_observed_trace_only': actual_round2}


def static_audit():
    files = [ROOT/f'src/{n}.py' for n in ('common', 'evaluate', 'train_candidates', 'gene_module_variogram',
                                        'alpha_selector', 'alpha_composition', 'round2', 'constrained_dependency')]
    files += [EVALUATOR, SNAPSHOT, V7/'src/evaluation/_metric_core.py',
              V7/'src/evaluation/snapshots/heldout.py', V8/'src/core.py', V8/'src/v8lib.py', V8/'src/d3_transport.py',
              Y/'t1_alpha_d3_h4_official_20261123/src/generate.py', ROOT/'src/metric_redteam.py']
    records = {str(p): {'sha256': sha(p), 'bytes': p.stat().st_size} for p in files if p.exists()}
    lock = read_json(ROOT/'configs/CODE_LOCK.json')
    lock_checks = {rel: {'locked': digest, 'observed': sha(ROOT/rel), 'matches': sha(ROOT/rel)==digest}
                   for rel, digest in lock.items()}
    imports = {}
    for p in files[:8]:
        if p.exists():
            tree = ast.parse(p.read_text())
            imports[p.name] = [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    complete = ROOT/'experiments/H2/GENERATION_COMPLETE.json'
    seal = read_json(complete) if complete.exists() else {}
    receipt_files = sorted((ROOT/'evidence/receipts/H2').glob('*/*.json'))
    return {'source_sha256': records, 'code_lock_checks': lock_checks, 'generation_imports': imports,
            'generation_complete': seal,
            'generation_complete_binds_packet_hashes': 'packet_SHA' in seal or 'packet_hashes' in seal,
            'generation_complete_binds_code_hashes': 'code_SHA' in seal or 'code_hashes' in seal,
            'existing_H2_receipt_count_at_audit': len(receipt_files),
            'reference_validation_limit': 'Existing receipts are metadata inputs only; no target cache/seal statistics or expression files loaded.',
            'cutoffs': {'H1': {'origin': 8.5, 'past': None, 'target': 9.5},
                        'H2': {'origin': 9.5, 'past': 8.5, 'target': 10.5},
                        'H3': {'origin': 8.5, 'past': None, 'target': 10.5},
                        'H4': {'origin': 10.5, 'past': 9.5, 'target': 12.5}},
            'isolation': 'Generation dependency source scan finds no evaluation import. evaluate CLI only H1/H2/H3; historical load rejects H4 before cache access. Same OS account can access both: this is code/process discipline, not a capability sandbox.',
            'target_PCA': 'Legitimate in score computation after prediction freeze; fitting predictor/features/quotas against target PCA would leak. Heldout builder uses target-half PCA30 randomized; snapshot uses PCA auto on full supplied truth, so actual historical target subset/solver are not an official-parity claim.',
            'BASE_reuse_limit': 'evaluate checks matrix SHA and evaluator __init__.py SHA but not old reference ID vs scorer stats, old window/split/seed fields, _metric_core.py SHA or budgets; it stamps current reference_SHA. Exact filenames provide intent, not full reuse identity enforcement.'}


def findings(report):
    refs = lambda p, **kw: source_ref(ROOT/f'src/{p}.py', **kw)
    return [
        {'id': 'BUG_PACKET_DONOR_MISALIGNMENT', 'severity': 'HIGH', 'status': 'REPRODUCED',
         'source': refs('common', function='packet'), 'evidence': report['packet_reproduction'],
         'impact': 'Canonicalized rows/IDs retain the unsorted prediction matrix. Current selectors already canonicalize, so present H2 candidate corruption is NOT established.',
         'recommendation_to_controller': 'Sort rows/IDs/prediction by one shared permutation, or reject noncanonical rows. Agent A does not patch production files.'},
        {'id': 'CONTROL_MODULE_SHUFFLE_CONFOUNDED', 'severity': 'HIGH', 'status': 'REPRODUCED',
         'source': refs('gene_module_variogram', function='apply'),
         'evidence': report['module_tests']['negative_control'],
         'impact': 'Cannot claim randomized module membership or covariance-only causality; per-gene mu/sd/ratio/basis coordinates are mismatched together.'},
        {'id': 'SEAL_IS_NOT_FULL_HASH_MANIFEST', 'severity': 'MEDIUM', 'status': 'SOURCE_CONFIRMED',
         'source': refs('evaluate', function='evaluate'),
         'impact': 'exists-only GENERATION_COMPLETE gate does not bind enumerated candidates, code, hashes or later round2. Packet+sidecar can both change after gate. Existing files are not evidence that tampering occurred.',
         'recommendation_to_controller': 'Freeze per-round code+packet+sidecar manifest before scoring; explicitly separate adaptive rounds.'},
        {'id': 'BASE_RECEIPT_REUSE_INCOMPLETE_IDENTITY', 'severity': 'MEDIUM', 'status': 'SOURCE_CONFIRMED',
         'source': refs('evaluate', needle="if name=='BASE'"), 'impact': report['static']['BASE_reuse_limit']},
        {'id': 'ROUND2_LOGMEAN_CONSTRAINT_NOT_GUARANTEED', 'severity': 'HIGH', 'status': 'MEASURED_AND_TRACE_CHECKED',
         'source': refs('constrained_dependency', function='balance'),
         'impact': '48 alternating projections have no convergence acceptance threshold; states<8 are skipped. Final row-mass closure can reintroduce logmean drift. Preserve and report residuals; do not label mean preservation successful.',
         'real_trace_files': list(report['official_and_H4']['round2_observed_trace_only']),
         'controller_reported_not_independently_computed': {'global_L2_approx': .183, 'AVC_CM_L2_approx': .117}},
        {'id': 'H4_UNSUPPORTED_ALPHA_NONNEUTRAL', 'severity': 'HIGH', 'status': 'SEAL_NUMERIC_EVIDENCE',
         'source': source_ref(Y/'t1_alpha_d3_h4_official_20261123/src/generate.py', function='prior'),
         'evidence': report['official_and_H4']['H4']['unsupported_alpha_after_NaN_to_zero_zscore'],
         'impact': 'Missing mapped alpha becomes 0 before z-scoring, while most supported alphas are ~0.5. Missing support therefore receives a strong negative composition multiplier, not neutral treatment. Existing champion is immutable; no E12.5 inference is warranted.'},
        {'id': 'NO_INDEPENDENT_BIOLOGICAL_VALIDATION', 'severity': 'HIGH', 'status': 'DESIGN_LIMIT',
         'impact': 'S1/S2 share the same released stage populations; eval seeds and alternating-cell technical halves are not embryo replicates. Round2 follows H2 dev observation. Strict gate success remains adaptive development evidence, not independent confirmation or E12.5 improvement.'},
        {'id': 'AUTONOMY_NOT_CERTIFIED', 'severity': 'HIGH', 'status': 'USER_DISCLOSED_HUMAN_INTERVENTION',
         'impact': 'Current development has multiple human interventions. Public rules allow pre-lock development but disallow intermediate-result steering inside a locked run. No complete untouched lock-to-prediction run is established; scored status/agent track is not autonomy certification.'},
        {'id': 'TANGENT_FIRST_ORDER_NOT_EXACT_CONSTRAINT', 'severity': 'MEDIUM', 'status': 'COMMENT_ONLY_NOT_IMPLEMENTED',
         'impact': 'For log-expression delta d, sum(exp(x)*d)=0 cancels first order only; count-mass changes by 0.5*sum(exp(x)*d^2)+higher orders. Closure perturbs gene logmeans. Check final support/nonnegativity, full and panel mass, fine-state mean residual, and effect-size attenuation; source-only error scaling is permitted but does not establish biology.'}
    ]


def markdown(report):
    m, o = report['metric_reconciliation'], report['official_and_H4']
    mod = report['module_tests']
    rules = report['public']['rules']['visible_lines']
    quotes = [line for line in rules if any(term in line for term in (
        'Agent Team: the method', 'After the lock,', 'Evidence must correspond',
        'Returned scores may', 'official P2 validation files supplied',
        'External data is excluded', 'P3 · Final test phase.'))]
    lines = ['# V10 子代理 A：公开规则与指标红队实证', '',
        f"UTC {report['created_utc']}。仅离线小型合成对账；不是官方认证或改进验证。", '',
        '本次是有人工介入的多轮开发。首批 H2 dev 已被观察，round2 是机制迭代；不能宣称完整自主 run 合规，也不能把同一 dev 上的 strict gate 当作独立验证。公开规则允许锁前人类研发，但锁后依据中间结果人工引导、改配置或代选输出会越过 Agent Team 边界。未审计到覆盖整个 lock-to-prediction 的完整原始证据链；agent track 和已评分状态不等于自治认证。', '',
        '公开来源为已下载 HTML，由 stdlib HTMLParser 提取可见文字，排除 script/style；未安装库、未联网。rules 页面 SHA256：'+report['public']['rules']['sha256']+'。evaluation 页面 SHA256：'+report['public']['evaluation']['sha256']+'。下载记录哈希均已核对。evaluation 可见内容仅为 T1 任务说明，不含 CSS/MMD 具体参数，不能宣称该页面证实官方逐位协议。', '',
        '公开规则原文摘录：', '']
    lines.extend('> '+q+'\n' for q in quotes)
    lines += ['', '指标实测：', '',
        f"- 合成 prediction=48×256、truth=40×256、reference=44×256；PCA12，MMD24/CSS20 cells。真实历史 ResearchScorer 方法经 AST 提取，仅小尺寸检查/采样上限替换；未调用 load 或读取真实统计缓存。四指标与 snapshot 对齐最大绝对误差 {max(m['abs_errors'].values()):.3g}。",
        f"- CSS 使用 p=.5、20000 次有放回有序基因对抽样，自配对丢弃不补抽，保留 {m['CSS_pairs_retained']} 对，唯一无序对 {m['CSS_unique_unordered_pairs']}。数值 {m['snapshot_raw']['CSS']:.12g}。不是 20000 对互异基因。",
        f"- DCS 是对预测/真实 logmean 差向量做 rank，再控制 reference pseudobulk rank 的 partial correlation。独立残差回归值 {m['DCS_residual_rank_correlation']:.12g}；不变输入与 .99×reference 都为 0。不是普通 Pearson/Spearman delta correlation。",
        f"- MMD5 的 gamma 乘数 [.25,.5,1,2,4]，去对角、用 n(n−1)，五核算术均值 {m['snapshot_raw']['MMD']:.12g}。它们不是 sigma 倍数；相同有限样本的原始 unbiased MMD²={m['MMD_identical_population_raw_U']:.12g} 可为负。",
        f"- frozen target 随机流以历史 n=3000 固定，不随预测行数推进。小例 n48→47 后 frozen/连续 snapshot CSS 差 {m['changed_n_47']['CSS_abs_gap']:.12g}，MMD 差 {m['changed_n_47']['MMD_abs_gap']:.12g}；公式一致不表示所有行数随机协议一致。",
        '- 目标 PCA 用于冻结之后的评分是正常的 evaluator 侧行为；用于 predictor 特征/拟合/配额则泄漏。历史 scorer 的 target-half PCA30/randomized、effect-size-only DE 与 snapshot 的完整 supplied-target PCA/auto、Wilcoxon+BH 并非严格官方等价。只读源码，未触碰真实 target 缓存。', '',
        '生成与源截止：H1/H3 origin8.5 无更早官方源，H2 origin9.5/past8.5，H4 origin10.5/past9.5；当前生成源码没有 evaluator import，历史 load 明确拒绝 H4。代码隔离是程序约定，非 OS 访问隔离。GENERATION_COMPLETE 仅存在性门禁，未绑定代码、候选与完整哈希清单；BASE 重用还缺旧 reference/窗口/split/seed/budget 与依赖源码一致性校验。', '',
        '重大代码问题已回报主控，未改生产文件：', '']
    for f in report['findings']:
        lines.append(f"- **{f['id']} [{f['severity']}]**：{f['impact']}")
    lines += ['', f"packet 实测：48/48 行 donor 绑定错配，stored prediction marker={report['packet_reproduction']['stored_first_row_prediction_marker']}, expected={report['packet_reproduction']['expected_marker']}。现有 selectors 已 canonicalize，因此不据此声称现有 H2 预测已损坏。", '',
        '模块与 round2 支持/质量核验：', '']
    for name, r in mod.items():
        if 'measurements' in r:
            a = r['measurements']
            lines.append(f"- {name}: zero-mask={a['zero_support_equal']}, D3未选面板bitwise={a['D3_outside_extra_panel_bitwise_equal']}, extra mass maxerr={a['extra_panel_mass_max_abs_error']:.6g}, full CP10K maxerr={a['full_CP10K_max_abs_error']:.6g}, logmean漂移L2={a['global_logmean_drift_L2_float64']:.6g}。")
    lines += ['', '以上小例支持 zero-support 与原 extra-panel count mass 保持（float32 误差内）。保留的是原输入质量，并非修复任何上游不合格 CP10K。正支持保留意味着无法产生原零位点的新表达；逐行 mass 归一化会改变 logmean 与预设协方差，zero explicit drift 也不保证 pseudobulk 不动。SHUFFLED_MODULE 未改变模块成员集合，仅乱配基因/参数；SHUFFLED_STATE 是循环移位且单 parent 时退化。', '',
        'round2 的 copula 在 row-mass closure 前保持各 fine-state 正值边际，但 closure 后不再保证；balance 48 次不带收敛验收，而且 <8 cells 的状态跳过。实际日志/sidecar 中的残差必须作为失败限制保留。', '']
    for name, rec in o['round2_observed_trace_only'].items():
        trace = rec['trace']
        lines.append(f"实际 {name} trace ({rec['path']}, SHA256={rec['sha256']}): postclosure_mean_drift_L2={trace.get('postclosure_mean_drift_L2')}。")
        if trace.get('per_state'):
            worst = max(trace['per_state'], key=lambda x: x['logmean_residual_L2'])
            lines.append('最大 per-state residual: '+json.dumps(worst, ensure_ascii=False)+'。')
    lines += ['', 'H4/champion 与官方历史回执：', '',
        f"- 原 GET request_0012（{o['receipt']['utc']}）确认 {o['receipt']['submission_id']} 已 scored，headline={o['receipt']['scores']['headline']}；四项 calibrated skill 分数及文件/矩阵 SHA 字段与 champion RESULT/GENERATION_SEAL 相符。本次未重读预测矩阵、未声称重新认证。",
        f"- 原 quota request_0015（{o['quota_receipt']['utc']}）记录 T1:test 2/2、validation_locked=true；P3 是整个 phase 每 board 两次，非每日恢复。本次未查询实时 quota、未提交、未用凭证。",
        '- H4 继承外部 E14.5 endpoint prior，因此不能笼统称所有输入 stage≤10.5；公开规则允许 >13.5 的外源，但须披露来源/分期及许可。官方 E10.5 使用须有 P3 opt-in；本审计只看到继承 source contract/锁定元数据，未认证 opt-in 的完整授权回执。E12.5 真值始终禁止。',
        '- 缺失 alpha 的实际后果：'+json.dumps(o['H4']['unsupported_alpha_after_NaN_to_zero_zscore'], ensure_ascii=False)+'。NaN→0 再 zscore 不等于 unsupported neutral。H4 历史警告与 source-only 技术支持不足不能靠 H2 dev 排名解除。',
        '- 只比较现有官方 skill 回执；未反演 skill、推断隐藏目标性质或据此构造预测。历史异账户/未配对 FULL 比较不构成因果对照。普通规则一人一账户一队，存在 alternate-account 字段不足以独立判定合规，需主控保留真实归属及适用类别证明。', '',
        '生物独立性：无经核验 embryo/donor replicate IDs；S1/S2 和 seed0/1/2 是细胞拆分/技术 RNG，技术半样本方向一致不等于生物重复。round2 以及其后任何 tangent 控制均属于同一 H2 dev 适应性研发。tangent 的一阶 count-mass 约束不保证 expm1 后精确质量，重归一化又可破坏 logmean；应报告最终误差及非恒等效应。', '',
        '执行边界：脚本安装 open audit hook，禁止打开 numeric.lock、所有磁盘 NPZ/H5AD/HDF5，禁止网络/subprocess，禁止写四个授权路径以外的文件。只从内存 BytesIO 保存/读回合成 packet；所有历史资产只读。/var/tmp 符号链接为主控已授权存储方案，不列违规。源码 SHA256、行号、数值及完整公开规则提取文本在 METRIC_REDTEAM.json。', '',
        '本报告不认证 Agent Team 完整自主合规，不认证官方 scorer parity，不宣称新的 E12.5 改进。']
    return '\n'.join(lines)+'\n'


def main():
    report = {'status': 'EXECUTED_OFFLINE_SYNTHETIC_REDTEAM',
              'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'runtime': {'python': sys.version, 'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__,
                          'threads': {k: os.environ[k] for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}},
              'scope': {'official_calls': 0, 'credential_use': False, 'numeric_lock_acquired': False,
                        'hidden_E12_5_read': False, 'real_expression_or_cache_arrays_opened': False,
                        'human_intervened_multi_round_development': True, 'full_autonomous_run_certified': False,
                        'project_symlink_to_var_tmp_authorized_by_controller': True}}
    report['public'] = public_evidence()
    report['metric_reconciliation'] = metrics()
    print('METRIC_FORMULA_PARITY', json.dumps(report['metric_reconciliation']['abs_errors']))
    report['packet_reproduction'] = packet_repro()
    print('PACKET_REPRODUCTION', json.dumps(report['packet_reproduction']))
    report['module_tests'] = module_tests()
    for name, result in report['module_tests'].items():
        print('MODULE_TEST', name, json.dumps(result, ensure_ascii=False))
    report['official_and_H4'] = official_and_h4()
    report['static'] = static_audit()
    report['findings'] = findings(report)
    (ROOT/'evidence/RULES_AGENT_COMPLIANCE.md').write_text(markdown(report))
    (ROOT/'evidence/METRIC_REDTEAM.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print('FINDINGS', json.dumps([{'id': f['id'], 'severity': f['severity'], 'status': f['status']} for f in report['findings']]))
    print('OFFICIAL_RECEIPT', json.dumps(report['official_and_H4']['receipt']))
    print('QUOTA_HISTORICAL_ONLY', json.dumps(report['official_and_H4']['quota_receipt']))
    print('COMPLETE', report['created_utc'])


if __name__ == '__main__':
    with (ROOT/'logs/metric_redteam.log').open('w', buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            main()
