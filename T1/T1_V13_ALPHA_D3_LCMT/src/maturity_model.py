"""Source-only, lineage-conditional scalar age ordering (LCMT).

fit_maturity(x_past, labels_past, x_origin, labels_origin, genes, parent_of,
             seed=1301, *, shuffle_stage=False) -> nested model dict
score_maturity(model, x, labels) -> (float32 scores, bool eligible, diagnostics)

Rows are cells, columns follow ``genes`` exactly; expression is nonnegative
log1p(CP10K), preferably CSR. Labels and parent_of keys are exact native strings:
no case folding, aliasing, fuzzy matches, or parent inference is performed.
The caller must use the identical gene order at scoring. No I/O or target access.

A parent shares one ridge-regularized pairwise logistic ranking vector. All
pairs compare past/origin cells of the SAME fine state. Features, nuisance
regression and the vector use TRAIN cells only. A frozen stratified held-cell
DEV split gates each fine state separately; the tested vector is not refitted.
The result ranks cells, and does not predict expression or an absolute age.

DEV is technical validation only: age and source file are confounded. Neither
positive DEV evidence nor shuffled/reversed controls demonstrate biological
replication, source invariance, or future-stage predictive validity.

Serialization: the tree contains only dict/list/str/bool/int/float/None and
ndarrays. A caller's recursive array serializer can preserve it directly.
Arrays: genes/allowed_states are Unicode; all indices int32; all fitted
parameters float64. Dict keys are native fine/parent strings. Version and exact
parameter shapes are recorded in MATURITY_METHOD_REVIEW.json and below.
"""

import hashlib
from collections.abc import Mapping

import numpy as np
from scipy import optimize, sparse, special, stats


SCHEMA_VERSION = "lcmt_pairwise_v1"
MAX_GENES = 128
MIN_CELLS_PER_STAGE = 32
DEV_FRACTION = 0.35
MIN_DEV_AUC = 0.60
MIN_DEV_EFFECT = 0.15
FDR_ALPHA = 0.05
RIDGE = 0.10
_CYCLE = {
    "s_phase": ("Mcm5", "Pcna", "Tyms", "Fen1", "Mcm2", "Mcm4", "Rrm1",
                "Ung", "Gins2", "Mcm6", "Cdc6", "Rrm2", "Cdc45", "Mcm3"),
    "g2m_phase": ("Hmgb2", "Cdk1", "Nusap1", "Ube2c", "Birc5", "Tpx2",
                  "Top2a", "Ndc80", "Cks2", "Nuf2", "Ccnb2", "Cenpf",
                  "Cdc20", "Ttk", "Ccnb1", "Aurkb"),
}
_NUISANCE = ["log_detected_genes", "log_log_expression_mass",
             "log_cp10k_mass", "s_phase_mean", "g2m_phase_mean"]


def _rng(seed, *parts):
    # Domain separation makes each state's split independent of iteration order.
    raw = repr((int(seed),) + parts).encode("utf8")
    return np.random.default_rng(int.from_bytes(hashlib.sha256(raw).digest()[:8], "little"))


def _matrix(x):
    a = sparse.csr_matrix(x, copy=False)
    if a.ndim != 2 or a.dtype.kind not in "fiu":
        raise ValueError("expression must be a numeric cells-by-genes matrix")
    if not np.isfinite(a.data).all() or np.any(a.data < 0):
        raise ValueError("expression must be finite nonnegative log1p(CP10K)")
    if not a.has_canonical_format or np.any(a.data == 0):
        a = a.copy()
        a.sum_duplicates()
        a.eliminate_zeros()
    return a


def _strings(values, n, name):
    a = np.asarray(values)
    if a.ndim != 1 or len(a) != n or any(not isinstance(v, (str, np.str_)) for v in a):
        raise ValueError(name + " must be one exact string per item")
    return a.astype(str)


def _nuisance(x, cycle_indices):
    out = np.zeros((x.shape[0], len(_NUISANCE)), dtype=np.float64)
    out[:, 0] = np.log1p(np.diff(x.indptr))
    out[:, 1] = np.log1p(np.asarray(x.sum(axis=1, dtype=np.float64)).ravel())
    # Linear CP10K mass is approximately constant for a complete panel. Never
    # call it raw library depth. Process row blocks to bound temporary memory.
    for start in range(0, x.shape[0], 2048):
        block = x[start:start + 2048].astype(np.float64)
        block.data = np.expm1(block.data)
        if not np.isfinite(block.data).all():
            raise ValueError("expression outside finite log1p(CP10K) range")
        out[start:start + block.shape[0], 2] = np.log1p(np.asarray(block.sum(axis=1)).ravel())
    for j, name in enumerate(_CYCLE, start=3):
        indices = cycle_indices[name]
        if len(indices):
            out[:, j] = np.asarray(x[:, indices].mean(axis=1)).ravel()
    return out


def _select_genes(x, fine, excluded):
    n = x.shape[0]
    counts = np.asarray(x.getnnz(axis=0)).ravel()
    means = np.asarray(x.mean(axis=0, dtype=np.float64)).ravel()
    second = np.asarray(x.multiply(x).mean(axis=0, dtype=np.float64)).ravel()
    # Variance within fine states, pooling both stages; between-state marker
    # variation cannot win selection merely because cell mixtures changed.
    within = second.copy()
    for label in np.unique(fine):
        rows = np.flatnonzero(fine == label)
        mu = np.asarray(x[rows].mean(axis=0, dtype=np.float64)).ravel()
        within -= (len(rows) / n) * mu * mu
    usable = (counts >= max(3, int(np.ceil(0.02 * n)))) & (within > 1e-7) & (means > 0)
    usable[excluded] = False
    ix = np.flatnonzero(usable)
    # Deterministic ties use original gene order; no DEV cells enter selection.
    ix = ix[np.lexsort((ix, -within[ix]))[:MAX_GENES]]
    return ix.astype(np.int32)


def _residualizer(y, nuisance, fine, stage):
    center = nuisance.mean(axis=0)
    scale = nuisance.std(axis=0)
    threshold = np.array([1e-6, 1e-6, 1e-3, 1e-6, 1e-6])
    active = np.flatnonzero(scale > threshold).astype(np.int32)
    center, scale = center[active], scale[active]
    z = (nuisance[:, active] - center) / scale
    z_within, y_within = z.copy(), y.copy()
    # Estimate nuisance effects from within fine-state/stage covariance so
    # unequal fine-state composition and stage offsets cannot set the slopes.
    for label in np.unique(fine):
        for age in (0, 1):
            rows = np.flatnonzero((fine == label) & (stage == age))
            z_within[rows] -= z_within[rows].mean(axis=0)
            y_within[rows] -= y_within[rows].mean(axis=0)
    beta = np.linalg.solve(z_within.T @ z_within + np.eye(len(active)) * 1e-3,
                           z_within.T @ y_within)
    residual = y - z @ beta
    # Scales use within-state/stage noise, not between-state offsets.
    noise = y_within - z_within @ beta
    gene_scale = np.maximum(noise.std(axis=0), 0.10)
    return active, center, scale, beta, gene_scale, residual / gene_scale


def _transform(parent, x, nuisance):
    y = x[:, parent["gene_indices"]].toarray().astype(np.float64)
    z = ((nuisance[:, parent["nuisance_indices"]] - parent["nuisance_center"])
         / parent["nuisance_scale"])
    return (y - z @ parent["nuisance_beta"]) / parent["gene_scale"]


def _head(y, fine, stage, seed, parent):
    pairs, sample_weights = [], []
    labels = np.unique(fine)
    for label in labels:
        past = np.flatnonzero((fine == label) & (stage == 0))
        origin = np.flatnonzero((fine == label) & (stage == 1))
        rng = _rng(seed, "pairs", parent, label)
        size = min(512, 4 * max(len(past), len(origin)))
        pairs.append(y[rng.choice(origin, size)] - y[rng.choice(past, size)])
        sample_weights.append(np.full(size, 1.0 / (len(labels) * size)))
    d, mass = np.vstack(pairs), np.concatenate(sample_weights)

    def loss(w):
        margin = d @ w
        value = np.dot(mass, np.logaddexp(0, -margin)) + 0.5 * RIDGE * np.dot(w, w)
        grad = -(d.T @ (mass * special.expit(-margin))) + RIDGE * w
        return float(value), grad

    result = optimize.minimize(loss, np.zeros(y.shape[1]), jac=True, method="L-BFGS-B",
                               options={"maxiter": 150, "ftol": 1e-10, "gtol": 1e-6})
    w = result.x
    norm = np.linalg.norm(w)
    if norm > 1e-12:
        w = w / norm
    return w, {"success": bool(result.success), "iterations": int(result.nit),
               "loss": float(result.fun), "message": str(result.message),
               "pairs": int(len(d)), "equal_fine_state_pair_mass": True}


def _correlations(scores, nuisance):
    if len(scores) < 2:
        return {name: 0.0 for name in _NUISANCE}
    a = scores - scores.mean()
    b = nuisance - nuisance.mean(axis=0)
    den = np.sqrt(np.dot(a, a) * np.sum(b * b, axis=0))
    # CP10K mass roundoff must not produce meaningless correlations.
    corr = np.divide(a @ b, den, out=np.zeros(len(_NUISANCE)), where=den > 1e-10)
    return {name: float(np.clip(value, -1, 1)) for name, value in zip(_NUISANCE, corr)}


def _dev_evidence(past, origin, nuisance_past, nuisance_origin, seed, label):
    test = stats.mannwhitneyu(origin, past, alternative="greater", method="asymptotic")
    auc = float(test.statistic / (len(past) * len(origin)))
    rng = _rng(seed, "dev_disjoint_pairs", label)
    n = min(len(past), len(origin))
    differences = origin[rng.permutation(len(origin))[:n]] - past[rng.permutation(len(past))[:n]]
    win = float(np.mean((differences > 0) + 0.5 * (differences == 0)))
    # Fixed 95% one-sided Hoeffding lower bound on disjoint held-cell pairs.
    lower = float(max(0, win - np.sqrt(np.log(1 / FDR_ALPHA) / (2 * n))))
    pooled = np.sqrt((np.var(past) + np.var(origin)) / 2)
    effect = float((origin.mean() - past.mean()) / max(pooled, 1e-8))
    return {"dev_auc": auc, "dev_reversed_score_auc": 1.0 - auc,
            "dev_wrong_stage_auc": 1.0 - auc, "dev_one_sided_p": float(test.pvalue),
            "dev_q": 1.0, "dev_standardized_effect": effect,
            "dev_disjoint_pairs": int(n), "dev_pair_win_rate": win,
            "dev_pair_win_lower95": lower,
            "dev_nuisance_correlations_past": _correlations(past, nuisance_past),
            "dev_nuisance_correlations_origin": _correlations(origin, nuisance_origin),
            "dev_nuisance_correlations_pooled": _correlations(
                np.concatenate([past, origin]), np.vstack([nuisance_past, nuisance_origin]))}


def _bh(states):
    labels = sorted(label for label, state in states.items() if "dev_one_sided_p" in state)
    if not labels:
        return
    p = np.array([states[label]["dev_one_sided_p"] for label in labels])
    order = np.argsort(p, kind="stable")
    q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    for ix, value in zip(order, q):
        states[labels[ix]]["dev_q"] = float(min(value, 1.0))


def fit_maturity(x_past, labels_past, x_origin, labels_origin, genes, parent_of,
                 seed=1301, *, shuffle_stage=False):
    """Fit source-only TRAIN head and freeze per-state held-cell DEV gates.

    parent_of: mapping exact fine string -> exact parent string. Unmapped,
    unmatched or undersampled states remain ineligible. ``shuffle_stage``
    permutes age assignments within matched fine states before splitting and
    recomputes the entire TRAIN/DEV pipeline; it never shuffles fine labels.
    """
    xp, xo = _matrix(x_past), _matrix(x_origin)
    if xp.shape[1] != xo.shape[1] or xp.shape[1] == 0:
        raise ValueError("source matrices need the same nonempty gene panel")
    genes = _strings(genes, xp.shape[1], "genes")
    if len(set(genes)) != len(genes):
        raise ValueError("genes must be unique and kept in identical order at scoring")
    lp = _strings(labels_past, xp.shape[0], "labels_past")
    lo = _strings(labels_origin, xo.shape[0], "labels_origin")
    if not isinstance(parent_of, Mapping) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in parent_of.items()):
        raise ValueError("parent_of must map exact fine strings to parent strings")
    x = sparse.vstack([xp, xo], format="csr")
    labels = np.concatenate([lp, lo])
    stage = np.concatenate([np.zeros(len(lp), dtype=np.int8), np.ones(len(lo), dtype=np.int8)])
    cycle = {name: np.array([i for i, g in enumerate(genes) if g in markers], dtype=np.int32)
             for name, markers in _CYCLE.items()}
    nuisance = _nuisance(x, cycle)
    states, splits = {}, {}
    for label in np.unique(labels):
        rows = np.flatnonzero(labels == label)
        npast, norigin = int(np.sum(stage[rows] == 0)), int(np.sum(stage[rows] == 1))
        state = {"parent": parent_of.get(str(label)), "eligible": False,
                 "n_past": npast, "n_origin": norigin, "center": 0.0, "scale": 1.0}
        states[str(label)] = state
        if label not in parent_of:
            state["reason"] = "no_exact_parent_mapping"
            continue
        if min(npast, norigin) == 0:
            state["reason"] = "no_exact_fine_state_match_across_stages"
            continue
        if shuffle_stage:
            stage[rows] = _rng(seed, "shuffle_stage", str(label)).permutation(stage[rows])
        if min(npast, norigin) < MIN_CELLS_PER_STAGE:
            state["reason"] = "insufficient_cells_per_stage"
            continue
        train, dev = [], []
        for age in (0, 1):
            ix = rows[stage[rows] == age]
            ix = _rng(seed, "split", str(label), age).permutation(ix)
            ndev = max(8, int(np.floor(len(ix) * DEV_FRACTION)))
            dev.extend(ix[:ndev])
            train.extend(ix[ndev:])
            state["n_train_" + ("past" if age == 0 else "origin")] = int(len(ix) - ndev)
            state["n_dev_" + ("past" if age == 0 else "origin")] = int(ndev)
        splits[str(label)] = (np.array(train, dtype=np.int64), np.array(dev, dtype=np.int64))
        state["reason"] = "awaiting_dev_validation"
    model = {
        "schema_version": SCHEMA_VERSION, "genes": genes, "parent_of": dict(parent_of),
        "cycle_gene_indices": cycle, "nuisance_names": list(_NUISANCE),
        "parents": {}, "states": states,
        "metadata": {
            "seed": int(seed), "shuffle_stage": bool(shuffle_stage),
            "objective": "within_exact_fine_state_pairwise_logistic_age_ordering",
            "max_genes_per_parent": MAX_GENES, "ridge": RIDGE,
            "dev_fraction": DEV_FRACTION, "min_cells_per_stage": MIN_CELLS_PER_STAGE,
            "acceptance": {"min_dev_auc": MIN_DEV_AUC, "min_dev_effect": MIN_DEV_EFFECT,
                           "max_bh_q": FDR_ALPHA, "min_disjoint_pair_lower95": 0.5,
                           "positive_train_direction": True, "optimizer_success": True},
            "validation": "single_stratified_held_cell_DEV_only_no_refit",
            "biological_replication": False, "independent_source_validation": False,
            "source_confounded": True, "absolute_age_calibrated": False,
            "source_caveat": "Age is confounded with file/source, including after technical DEV passes.",
            "raw_library_depth_available": False,
            "depth_caveat": "CP10K mass is not raw depth; invariant mass is dropped. Detected genes and log expression mass are proxies.",
            "cycle_marker_matching": "exact mouse symbols only; absent modules are omitted",
            "score": "tanh((residual_gene_projection - TRAIN_origin_state_mean) / TRAIN_within_stage_sd)",
            "unknown_policy": "zero_score_and_false_eligibility",
            "gene_order_contract": "caller supplies identical genes and order to scoring",
            "input_roles": {"past": "earlier exact native supervision", "origin": "later exact native supervision"},
        },
    }
    excluded = np.concatenate(list(cycle.values()))
    for parent_name in sorted(set(parent_of[label] for label in splits)):
        matched = sorted(label for label in splits if parent_of[label] == parent_name)
        train = np.concatenate([splits[label][0] for label in matched])
        dev = np.concatenate([splits[label][1] for label in matched])
        indices = _select_genes(x[train], labels[train], excluded)
        if not len(indices):
            for label in matched:
                states[label]["reason"] = "no_variable_noncycle_training_genes"
            continue
        y = x[train][:, indices].toarray().astype(np.float64)
        active, center, scale, beta, gene_scale, residual = _residualizer(
            y, nuisance[train], labels[train], stage[train])
        weights, optimization = _head(residual, labels[train], stage[train], seed, parent_name)
        parent = {
            "gene_indices": indices, "nuisance_indices": active,
            "nuisance_center": center, "nuisance_scale": scale,
            "nuisance_beta": beta, "gene_scale": gene_scale, "weights": weights,
            "allowed_states": np.array([], dtype=str), "dev_auc_by_state": {},
            "nuisance_correlations_by_state": {},
            "metadata": {"n_train": int(len(train)), "n_dev": int(len(dev)),
                         "n_features": int(len(indices)), "optimization": optimization,
                         "matched_states": matched, "dev_only": True,
                         "active_nuisances": [_NUISANCE[i] for i in active],
                         "dropped_nuisances": [name for i, name in enumerate(_NUISANCE) if i not in active]},
        }
        model["parents"][parent_name] = parent
        train_score = residual @ weights
        dev_score = _transform(parent, x[dev], nuisance[dev]) @ weights
        for label in matched:
            a = train_score[(labels[train] == label) & (stage[train] == 0)]
            b = train_score[(labels[train] == label) & (stage[train] == 1)]
            states[label]["center"] = float(b.mean())
            states[label]["scale"] = float(max(np.sqrt((np.var(a) + np.var(b)) / 2), 0.10))
            states[label]["train_stage_gap"] = float(b.mean() - a.mean())
            past = (labels[dev] == label) & (stage[dev] == 0)
            origin = (labels[dev] == label) & (stage[dev] == 1)
            states[label].update(_dev_evidence(dev_score[past], dev_score[origin],
                                               nuisance[dev][past], nuisance[dev][origin], seed, label))
            parent["dev_auc_by_state"][label] = states[label]["dev_auc"]
            parent["nuisance_correlations_by_state"][label] = {
                group: states[label]["dev_nuisance_correlations_" + group]
                for group in ("past", "origin", "pooled")}
    _bh(states)
    for label, state in states.items():
        if "dev_auc" not in state:
            continue
        parent = model["parents"][state["parent"]]
        accepted = (state["dev_auc"] >= MIN_DEV_AUC
                    and state["dev_standardized_effect"] >= MIN_DEV_EFFECT
                    and state["dev_pair_win_lower95"] > 0.5
                    and state["dev_q"] <= FDR_ALPHA and state["train_stage_gap"] > 0
                    and parent["metadata"]["optimization"]["success"])
        state["eligible"] = bool(accepted)
        state["reason"] = "held_cell_DEV_direction_pass" if accepted else "held_cell_DEV_direction_not_established"
    for name, parent in model["parents"].items():
        parent["allowed_states"] = np.array(sorted(
            label for label, s in states.items() if s["parent"] == name and s["eligible"]), dtype=str)
    return model


def score_maturity(model, x, labels):
    """Return (scores[n] float32 in [-1,1], eligible[n] bool, diagnostics dict).

    A zero score for eligible cells denotes the TRAIN origin center, whereas
    eligible=False explicitly denotes fallback. Scores order cells within an
    exact fine state; magnitudes are not comparable biological ages. No fitting
    or gate updates occur here. Unseen, unmapped and rejected labels return 0.
    Diagnostics includes input score/nuisance correlations per eligible state;
    these correlations never gate or tune the model.
    """
    if model.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported maturity model schema")
    x = _matrix(x)
    if x.shape[1] != len(model["genes"]):
        raise ValueError("scoring gene count differs from fitted panel")
    labels = _strings(labels, x.shape[0], "labels")
    scores = np.zeros(x.shape[0], dtype=np.float32)
    eligible = np.zeros(x.shape[0], dtype=bool)
    diagnostics = {"schema_version": SCHEMA_VERSION, "states": {},
                   "validation": "held_cell_DEV_only", "source_confounded": True}
    nuisance = None
    for label in np.unique(labels):
        rows = np.flatnonzero(labels == label)
        state = model["states"].get(str(label))
        if state is None or not state["eligible"]:
            diagnostics["states"][str(label)] = {
                "n_cells": int(len(rows)), "eligible": False,
                "reason": "unknown_exact_state" if state is None else state["reason"]}
            continue
        if nuisance is None:
            nuisance = _nuisance(x, model["cycle_gene_indices"])
        parent = model["parents"][state["parent"]]
        if label not in parent["allowed_states"]:
            raise ValueError("inconsistent model state eligibility")
        projection = _transform(parent, x[rows], nuisance[rows]) @ parent["weights"]
        scores[rows] = np.tanh((projection - state["center"]) / state["scale"]).astype(np.float32)
        eligible[rows] = True
        diagnostics["states"][str(label)] = {
            "n_cells": int(len(rows)), "eligible": True, "dev_auc": state["dev_auc"],
            "nuisance_correlations": _correlations(scores[rows].astype(np.float64), nuisance[rows])}
    diagnostics["n_eligible"] = int(eligible.sum())
    diagnostics["n_fallback"] = int(len(eligible) - eligible.sum())
    return scores, eligible, diagnostics
