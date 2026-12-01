"""Strict held-out target adapter for the Oracle red-team audit.

This module never modifies the frozen official scorer. It rebuilds the four
metrics against a *diagnostic* target subset:

    target cells --(pre-frozen split seed)--> fit half | held-out half

Every target-side statistic (mean, DE truth set, PCA basis, MMD bandwidth,
CSS variogram) is computed from the held-out half only. Predictions are never
generated from anything in this module; they are frozen first.

The DE truth set uses the documented effect-size rule |mean(cond)-mean(ref)| >=
0.25. That rule is checked against the official Wilcoxon+BH truth set on the
full target (see `effect_rule_check`); the frozen scorer's own docstring records
that the BH step is inert once the effect floor binds.
"""
import gc
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from common import (GIB, OBJECTIVE, ROOT, STAB, WINDOWS, arrays, disk_check,
                    make_engine, official_origin, save_json, save_npz, sha)

SPLIT_SEEDS = (20261117, 20261118)
SPLIT_LABEL = {20261117: 'S1', 20261118: 'S2'}
EVAL_SEEDS = (0, 1, 2)
MIN_LFC = 0.25
N_PC = 30


def _core():
    path = Path(__file__).resolve().parents[1] / 'src' / '_metric_snapshot.py'
    if not path.exists():
        path = STAB.parent / 't1_round1/t1exec/metric_snapshot.py'
    spec = importlib.util.spec_from_file_location('t1_metric_snapshot_snapshot', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CORE = _core()


def split_indices(n, split_seed):
    perm = np.random.default_rng(split_seed).permutation(n)
    half = n // 2
    return np.sort(perm[:half]), np.sort(perm[half:])


def cache_dir(window, split_seed):
    tag = SPLIT_LABEL[split_seed]
    return ROOT / 'evidence' / 'holdout_cache' / f'{window}_{tag}'


def effect_rule_check(window):
    """Does |means(target)-means(reference)| >= 0.25 reproduce the official
    up/down truth sets on the *full* target? Recorded, never used for fitting."""
    engine = make_engine(window)
    rm = np.asarray(engine['stats']['reference_mean'], float)
    tm = np.asarray(engine['stats']['target_mean'], float)
    up = np.asarray(engine['stats']['up'], int)
    dn = np.asarray(engine['stats']['down'], int)
    lfc = tm - rm
    up_rule = np.flatnonzero(lfc >= MIN_LFC)
    dn_rule = np.flatnonzero(lfc <= -MIN_LFC)
    return dict(window=window,
                official_up=int(len(up)), official_down=int(len(dn)),
                rule_up=int(len(up_rule)), rule_down=int(len(dn_rule)),
                up_exact_set_equal=bool(np.array_equal(np.sort(up), up_rule)),
                down_exact_set_equal=bool(np.array_equal(np.sort(dn), dn_rule)),
                up_overlap_frac=float(len(np.intersect1d(up, up_rule)) / max(len(up), 1)),
                down_overlap_frac=float(len(np.intersect1d(dn, dn_rule)) / max(len(dn), 1)))


def _sample_reference(truth, zt, seed):
    rng = np.random.default_rng(seed)
    ar = rng.choice(3000, 2000, False)
    br = rng.choice(len(truth), min(2000, len(truth)), False)
    b = zt[br].astype(float)
    d = cdist(b, b, 'sqeuclidean')
    gamma = 1 / (np.median(d[d > 0]) + 1e-9)
    parts = []
    for scale in (.25, .5, 1, 2, 4):
        k = np.exp(-gamma * scale * d)
        np.fill_diagonal(k, 0)
        parts.append(float(k.sum() / (len(b) * (len(b) - 1))))
    rng = np.random.default_rng(seed)
    cr = rng.choice(3000, 1500, False)
    ct = rng.choice(len(truth), min(1500, len(truth)), False)
    i = rng.integers(0, truth.shape[1], 20000)
    j = rng.integers(0, truth.shape[1], 20000)
    keep = i != j
    i, j = i[keep], j[keep]
    vb = np.empty(len(i))
    for lo in range(0, len(i), 256):
        sl = slice(lo, lo + 256)
        a = truth[np.ix_(ct, i[sl])].astype(float)
        b0 = truth[np.ix_(ct, j[sl])].astype(float)
        vb[sl] = np.sqrt(abs(a - b0)).mean(0)
    return dict(ar=ar, br=br, b=b.astype('f4'), gamma=float(gamma),
                bb=np.asarray(parts, 'f8'), cr=cr, ct=ct, i=i.astype('i4'),
                j=j.astype('i4'), vb=vb.astype('f8'))


def build_cache(window, split_seed, force=False):
    """One-off: fit the held-out diagnostic evaluator and persist its statistics."""
    out = cache_dir(window, split_seed)
    stamp = out / 'SEALED.json'
    if stamp.exists() and not force:
        return json.loads(stamp.read_text())
    disk_check(2 * GIB)
    from sklearn.decomposition import PCA

    spec = WINDOWS[window]
    truth_sparse, labels_y, ids_y, _ = official_origin(spec['target'])
    n = truth_sparse.shape[0]
    fit_rows, ho_rows = split_indices(n, split_seed)
    engine = make_engine(window)
    rm = np.asarray(engine['stats']['reference_mean'], float)

    truth = np.asarray(truth_sparse[ho_rows].toarray(), dtype='f4')
    del truth_sparse
    gc.collect()
    tm = truth.astype(np.float64).mean(0)
    lfc = tm - rm
    up = np.flatnonzero(lfc >= MIN_LFC).astype('i4')
    dn = np.flatnonzero(lfc <= -MIN_LFC).astype('i4')

    pca = PCA(n_components=N_PC, random_state=0, svd_solver='randomized').fit(truth)
    zt = pca.transform(truth).astype('f4')
    comps = np.asarray(pca.components_, dtype='f8')
    mean = np.asarray(pca.mean_, dtype='f8')
    chance = max(CORE._signed_overlap(rm, up, dn)[0], CORE._signed_overlap(-rm, up, dn)[0])

    payload = dict(comps=comps, mean=mean, zt=zt, rm=rm, tm=tm, up=up, dn=dn,
                   chance=np.float64(chance), fit_rows=fit_rows.astype('i4'),
                   ho_rows=ho_rows.astype('i4'))
    for seed in EVAL_SEEDS:
        ref = _sample_reference(truth, zt, seed)
        for k, v in ref.items():
            payload[f's{seed}_{k}'] = v
    del truth
    gc.collect()
    save_npz(out / 'STATS.npz', **payload)
    meta = dict(window=window, split_seed=int(split_seed), split_label=SPLIT_LABEL[split_seed],
                target=spec['target'], n_target=int(n),
                n_fit=int(len(fit_rows)), n_heldout=int(len(ho_rows)),
                fit_rows_sha256=sha_rows(fit_rows), heldout_rows_sha256=sha_rows(ho_rows),
                up=int(len(up)), down=int(len(dn)), chance=float(chance),
                pca='PCA(30, random_state=0, randomized) fitted on held-out cells only',
                de_rule=f'|mean(heldout)-mean(reference)| >= {MIN_LFC}',
                eval_seeds=list(EVAL_SEEDS),
                stats_sha256=sha(out / 'STATS.npz'),
                isolation='fit half: Oracle statistics only; held-out half: evaluation only; '
                          'no optimizer in this round reads held-out cells or held-out statistics',
                evidence='STRICT_HELDOUT_DIAGNOSTIC_ADAPTER')
    save_json(stamp, meta)
    return meta


def sha_rows(rows):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(rows, dtype='i8').tobytes()).hexdigest()


class HoldoutScorer:
    def __init__(self, stats, window):
        self.window = window
        self.stats = stats
        self.rm = np.asarray(stats['rm'], float)
        self.tm = np.asarray(stats['tm'], float)
        self.up = np.asarray(stats['up'], int)
        self.dn = np.asarray(stats['dn'], int)
        self.chance = float(stats['chance'])
        self.comps = np.asarray(stats['comps'], float)
        self.mean = np.asarray(stats['mean'], float)
        self._target_cache = {}

    def project(self, pred):
        return np.asarray(pred @ self.comps.T, dtype=np.float64) - self.mean @ self.comps.T

    def target_data(self, seed):
        if seed in self._target_cache:
            return self._target_cache[seed]
        s = self.stats
        value = dict(ar=s[f's{seed}_ar'], br=s[f's{seed}_br'], b=s[f's{seed}_b'],
                     gamma=float(s[f's{seed}_gamma']), bb=np.asarray(s[f's{seed}_bb'], float),
                     cr=s[f's{seed}_cr'], ct=s[f's{seed}_ct'], i=s[f's{seed}_i'],
                     j=s[f's{seed}_j'], vb=np.asarray(s[f's{seed}_vb'], float))
        self._target_cache[seed] = value
        return value

    def score(self, pred, projected, seed):
        t = self.target_data(seed)
        pm = CORE.pseudobulk(np.asarray(pred))
        delta = pm - self.rm
        ordering = np.argsort(-delta.astype(float))
        pu = ordering[:len(self.up)]
        pd = ordering[-len(self.dn):] if len(self.dn) else np.array([], int)
        hu = len(np.intersect1d(pu, self.up))
        hd = len(np.intersect1d(pd, self.dn))
        overlap = (hu + hd) / (len(self.up) + len(self.dn))
        des = (overlap - self.chance) / (1 - self.chance)
        if np.std(delta) < .01 * np.std(self.tm - self.rm):
            des = 0.
        dcs = CORE.de_direction(pm[None], self.tm[None], self.rm[None])
        va = np.empty(len(t['i']))
        for lo in range(0, len(va), 256):
            sl = slice(lo, lo + 256)
            a = pred[np.ix_(t['cr'], t['i'][sl])].astype(float)
            b = pred[np.ix_(t['cr'], t['j'][sl])].astype(float)
            va[sl] = np.sqrt(abs(a - b)).mean(0)
        css = float(np.mean((va - t['vb']) ** 2))
        a = projected[t['ar']].astype(float)
        aa = cdist(a, a, 'sqeuclidean')
        ab = cdist(a, t['b'], 'sqeuclidean')
        parts = []
        for index, scale in enumerate((.25, .5, 1, 2, 4)):
            kaa = np.exp(-t['gamma'] * scale * aa)
            np.fill_diagonal(kaa, 0)
            kab = np.exp(-t['gamma'] * scale * ab)
            parts.append(float(kaa.sum() / (len(a) * (len(a) - 1)) + t['bb'][index] - 2 * kab.mean()))
        return dict(raw=dict(DES=float(des), DCS=float(dcs), MMD=float(np.mean(parts)), CSS=css),
                    up_hits=int(hu), down_hits=int(hd),
                    MMD_components=parts, gene_pair_count=int(len(t['i'])))


def load(window, split_seed):
    out = cache_dir(window, split_seed)
    meta = json.loads((out / 'SEALED.json').read_text())
    stats = arrays(out / 'STATS.npz')
    return HoldoutScorer(stats, window), meta


def load_prediction(path):
    import h5py
    with h5py.File(path, 'r') as f:
        return np.asarray(f['X'][:], dtype='f4')
