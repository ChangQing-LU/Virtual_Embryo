"""Hash-bound offline research evaluator. Caller owns core.numeric_lock().
load(window, split) returns scorer; legacy tuple unpacking also works.
Canonicalize by stable source ID before project/score, or use score_canonical.
"""
import hashlib
import io
import json
from pathlib import Path
from types import MappingProxyType
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from . import _metric_core as CORE
HERE = Path(__file__).resolve().parent
EVAL_SEEDS = (0, 1, 2)
SPLIT_SEEDS = (20261117, 20261118)
SPLIT_LABEL = dict(zip(SPLIT_SEEDS, ('S1', 'S2')))


def _validated(pred, genes):
    if sparse.issparse(pred):
        pred = pred.toarray()
    pred = np.asarray(pred)
    if pred.ndim != 2 or pred.shape[1] != genes:
        raise ValueError(f'prediction shape must be (n,{genes})')
    if not 1000 <= len(pred) <= 5118:
        raise ValueError('prediction rows must be in [1000,5118]')
    if pred.dtype.kind != 'f' or not np.all(np.isfinite(pred)) or np.any(pred < 0):
        raise ValueError('prediction must be finite nonnegative floating point')
    return pred


def prediction_indices(n, seed, mmd_budget=2000, css_budget=1500):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 1000 <= n <= 5118:
        raise ValueError('prediction rows must be an integer in [1000,5118]')
    if seed not in EVAL_SEEDS:
        raise ValueError('only frozen evaluation seeds 0,1,2 are admitted')
    for name, budget, maximum in (("mmd_budget", mmd_budget, 2000), ("css_budget", css_budget, 1500)):
        if isinstance(budget, bool) or not isinstance(budget, (int, np.integer)) or not 2 <= budget <= maximum:
            raise ValueError(f"{name} must be an integer in [2,{maximum}]")
    # Two deliberately reset RNG domains match V5 exactly at n=3000.
    # Frozen target streams never advance with prediction row count.
    ar = np.random.default_rng(seed).choice(n, min(mmd_budget, n), replace=False)
    cr = np.random.default_rng(seed).choice(n, min(css_budget, n), replace=False)
    return ar, cr


def canonicalize(pred, source_ids):
    ids = np.asarray(source_ids).astype(str)
    if ids.ndim != 1 or len(ids) != pred.shape[0]:
        raise ValueError('source ID count must match prediction rows')
    if any(not s for s in ids):
        raise ValueError('source IDs must be nonempty')
    order = np.argsort(ids, kind='stable')
    return pred[order], ids[order], order

class ResearchScorer:
    def __init__(self, stats, window, mmd_budget=2000, css_budget=1500):
        prediction_indices(1000, 0, mmd_budget, css_budget)
        self.mmd_budget = mmd_budget
        self.css_budget = css_budget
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
        pred = _validated(pred, self.comps.shape[1])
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
        pred = _validated(pred, self.comps.shape[1])
        projected = np.asarray(projected)
        if projected.shape != (len(pred), self.comps.shape[0]) or not np.all(np.isfinite(projected)):
            raise ValueError("projected shape/finite mismatch")
        t = dict(self.target_data(seed))
        t["ar"], t["cr"] = prediction_indices(len(pred), seed, self.mmd_budget, self.css_budget)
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


def _iter_scorer(self):
    return iter((self, self.meta))


ResearchScorer.__iter__ = _iter_scorer
HoldoutScorer = ResearchScorer


def load(window, split, *, mmd_budget=2000, css_budget=1500):
    if window not in ('H1', 'H2', 'H3'):
        raise PermissionError('only historical H1/H2/H3 caches; H4 truth unavailable')
    if split in SPLIT_LABEL:
        tag = SPLIT_LABEL[split]
    elif split in ('S1', 'S2'):
        tag = split
    else:
        raise ValueError('split must be S1/S2 or 20261117/20261118')
    provenance = json.loads((HERE / 'provenance.json').read_text())
    record = provenance['caches'][f'{window}_{tag}']
    cache = Path(record['cache'])
    seal_bytes = (cache / 'SEALED.json').read_bytes()
    if hashlib.sha256(seal_bytes).hexdigest() != record['seal_sha256']:
        raise ValueError('SEALED.json hash mismatch')
    meta = json.loads(seal_bytes)
    payload = (cache / 'STATS.npz').read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != record['stats_sha256'] or digest != meta['stats_sha256']:
        raise ValueError('STATS.npz hash mismatch')
    if meta['window'] != window or meta['split_label'] != tag:
        raise ValueError('sealed cache identity mismatch')
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        stats = {k: archive[k] for k in archive.files}
    for v in stats.values():
        v.flags.writeable = False
    scorer = ResearchScorer(MappingProxyType(stats), window, mmd_budget=mmd_budget, css_budget=css_budget)
    scorer.meta = dict(meta, stats_verified_sha256=digest, seal_verified_sha256=record['seal_sha256'],
                       metric_scale='RESEARCH_RAW', server_headline=None,
                       prediction_MMD_budget=mmd_budget, prediction_CSS_budget=css_budget,
                       target_MMD_budget=2000, target_CSS_budget=1500,
                       prediction_population='all rows; source-ID canonicalized by outer interface',
                       target_reference_stream='V5 frozen s{seed}_b/gamma/bb/ct/i/j/vb, independent of n',
                       independence='development cell split and technical RNG, not independent biological replication')
    return scorer


def score_canonical(scorer, pred, source_ids, seed=0):
    pred, ids, order = canonicalize(pred, source_ids)
    pred = _validated(pred, scorer.comps.shape[1])
    result = scorer.score(pred, scorer.project(pred), seed)
    result['n_prediction'] = len(pred)
    result['n_MMD'] = min(scorer.mmd_budget, len(pred))
    result['n_CSS'] = min(scorer.css_budget, len(pred))
    result['source_ids_sha256'] = hashlib.sha256(json.dumps(ids.tolist(), ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    return result
