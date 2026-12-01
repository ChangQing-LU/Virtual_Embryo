"""Verbatim pure metric functions; local snapshot, NOT online parity certification."""
from __future__ import annotations
import numpy as np
from scipy import sparse
MIN_LFC = 0.25

def to_dense(X): return X.toarray() if sparse.issparse(X) else np.asarray(X)

def pseudobulk(X): return np.asarray(to_dense(X).mean(0)).ravel()

def _ranks(v):
    from scipy.stats import rankdata
    return rankdata(np.asarray(v, float))

def de_genes(X_cond, X_ref, alpha=0.05, min_lfc=MIN_LFC, min_cells=10):
    """Significant DE genes, split by direction, by Wilcoxon rank-sum + Benjamini-Hochberg FDR at `alpha`
    and an effect of at least `min_lfc` in mean log-expression.

    Returns (up_indices, down_indices, lfc). Note the FDR step is, on this data, inert once the effect-size
    floor is applied -- the returned set is identical to {|lfc| >= min_lfc}, verified 107/107 on Task 1 and
    78/78 on Task 3. It is kept because it will start to bind on smaller cell counts or a wider panel, but
    the honest description of this selection is "genes whose mean moved by at least `min_lfc`", and the
    scoring below is built so that this does not matter: only the *ranking* of the truth's genes is used.
    """
    from scipy.stats import mannwhitneyu
    A, B = to_dense(X_cond), to_dense(X_ref)
    lfc = pseudobulk(A) - pseudobulk(B)
    if A.shape[0] < min_cells or B.shape[0] < min_cells:
        return np.array([], int), np.array([], int), lfc
    with np.errstate(all="ignore"):
        stat, p = mannwhitneyu(A, B, axis=0, alternative="two-sided")     # tie-corrected by default
    p = np.nan_to_num(p, nan=1.0)
    order = np.argsort(p); m = len(p)
    below = p[order] <= alpha * (np.arange(1, m + 1) / m)                 # Benjamini-Hochberg
    k = int(np.max(np.where(below)[0]) + 1) if below.any() else 0
    sig = order[:k]
    if min_lfc > 0: sig = sig[np.abs(lfc[sig]) >= min_lfc]
    return sig[lfc[sig] > 0], sig[lfc[sig] < 0], lfc

def _signed_overlap(lfc_pred, up_true, dn_true):
    """Take the prediction's top-|up_true| genes by logFC and bottom-|dn_true|, and intersect like with like.

    Rank-based, so multiplying the prediction's delta by any positive constant leaves this unchanged; and
    sign-split, so negating the prediction moves its up-genes into the down slot where they no longer match.
    """
    n_up, n_dn = len(up_true), len(dn_true)
    if n_up + n_dn == 0: return float("nan"), 0
    order = np.argsort(-np.asarray(lfc_pred, float))                      # most positive first
    pred_up = order[:n_up]
    pred_dn = order[len(order) - n_dn:] if n_dn else np.array([], int)
    hit = len(np.intersect1d(pred_up, up_true)) + len(np.intersect1d(pred_dn, dn_true))
    return hit / (n_up + n_dn), n_up + n_dn

def de_score(pred_X, true_X, ref_X, alpha=0.05, min_lfc=MIN_LFC):
    """**Differential-expression score** — did the prediction name the genes that actually change, and move
    them the right way, beyond what a biology-free submission achieves?

    The truth defines how many genes go up and how many go down (`n_up`, `n_dn`) against the reference
    condition. The prediction is then asked for exactly that many, ranked by its own logFC, and up is matched
    against up and down against down. The score is reported relative to a **measured** null: the same
    construction applied to a ranking by the reference's own mean expression, which is precisely what the
    "resubmit the input stage, scaled" attack produces.

        de_score = (overlap - chance) / (1 - chance)

    0 = no better than ranking genes by how highly expressed they already are; negative = worse; 1 = the
    truth's own DE sets. A prediction with no change scores 0 (guarded relatively, because `pseudobulk`
    averages float32 and two bit-identical arrays in different buffers differ by ~1e-5).

    Returns a dict: score, raw, chance (expression-magnitude null), chance_uniform (the hypergeometric null,
    reported for continuity with earlier versions), n_up, n_dn, n_true.
    """
    up_t, dn_t, _ = de_genes(true_X, ref_X, alpha, min_lfc)
    G = int(true_X.shape[1]); nan = float("nan")
    n_true = len(up_t) + len(dn_t)
    out = {"score": nan, "raw": nan, "chance": nan, "chance_uniform": nan,
           "n_up": len(up_t), "n_dn": len(dn_t), "n_true": n_true}
    if n_true == 0: return out

    dp = pseudobulk(pred_X) - pseudobulk(ref_X)
    dt = pseudobulk(true_X) - pseudobulk(ref_X)
    # The expression-magnitude null, in BOTH orientations. Scaling the reference UP gives a delta proportional
    # to +pb(ref); scaling it DOWN gives -pb(ref), which puts the most highly expressed genes in the
    # down-regulated slot. Both are biology-free, and only covering the first left the "0.99 x reference"
    # submission scoring 0.29 — above a real model — because many genuinely down-regulated genes are highly
    # expressed. The null is the BETTER of the two, i.e. the best a submission can do knowing only how highly
    # expressed each gene already is.
    pb_ref = pseudobulk(ref_X)
    c_up, _ = _signed_overlap(pb_ref, up_t, dn_t)
    c_dn, _ = _signed_overlap(-pb_ref, up_t, dn_t)
    chance = max(c_up, c_dn)
    out["chance"] = float(chance)
    out["chance_uniform"] = float(n_true / G)
    if np.std(dt) < 1e-12: return out
    if np.std(dp) < 1e-2 * np.std(dt):                                    # predicted no change
        out.update(score=0.0, raw=0.0); return out

    raw, _ = _signed_overlap(dp, up_t, dn_t)
    out["raw"] = float(raw)
    out["score"] = float((raw - chance) / (1 - chance)) if chance < 1 else nan
    return out

def de_direction(pred_X, true_X, ref_X):
    """Signed agreement of the change, **with the reference expression level partialled out**.

    Rank-partial correlation of the predicted and observed logFC vectors, controlling for the reference's own
    pseudobulk. Without the control, submitting 0.99 x the reference scored 0.31 (Task 1) and 0.54 (Task 3),
    beating every real model: its delta is exactly proportional to -pb(ref), and the true developmental change
    is itself correlated with expression level, so the two agree for a reason that has nothing to do with the
    prediction. Partialling that shared component out leaves only agreement the reference cannot explain.
    Returns 0.0 for a prediction with no change.
    """
    dp = pseudobulk(pred_X) - pseudobulk(ref_X)
    dt = pseudobulk(true_X) - pseudobulk(ref_X)
    if np.std(dt) < 1e-12 or np.std(dp) < 1e-2 * np.std(dt): return 0.0
    rp, rt, rr = _ranks(dp), _ranks(dt), _ranks(pseudobulk(ref_X))
    C = np.corrcoef(np.vstack([rp, rt, rr]))
    if not np.all(np.isfinite(C)): return 0.0
    # If the prediction's change is (anti)collinear with the reference's expression level, it carries no
    # information the reference does not already have, and the partial correlation is 0/0. Return 0 rather
    # than the amplified float32 noise that 0/0 produces: a submission of 0.99 x the reference has
    # |corr(rank dp, rank pb_ref)| = 1 up to rounding, and the unguarded ratio handed it 0.047.
    if 1.0 - abs(C[0, 2]) < 1e-6: return 0.0
    num = C[0, 1] - C[0, 2] * C[1, 2]
    den = np.sqrt(max((1 - C[0, 2] ** 2) * (1 - C[1, 2] ** 2), 1e-12))
    r = num / den
    return float(np.clip(r, -1.0, 1.0)) if np.isfinite(r) else 0.0

def mmd_unbiased(pred_X, true_X, n=2000, n_pc=30, seed=0, scales=(0.25, 0.5, 1.0, 2.0, 4.0)):
    """**Unbiased** multi-kernel RBF-MMD^2 in a PCA space fitted on the observed cells only.

    Two fixes over the previous version. The kernel diagonals are dropped (n(n-1) and m(m-1) denominators),
    because the biased estimator's diagonal term put the "oracle" at 0.0004 rather than 0 -- ~2/n, a pure
    finite-sample artefact that the skill rescaling then treated as the ceiling. And the bandwidth is a
    mixture over `scales` around the truth's median heuristic rather than one value, so a submission cannot
    sit in the blind spot of a single kernel width. The PCA basis and the bandwidth are both properties of
    the target alone, identical for every submission.

    Still note the residual limitation, which no bandwidth mixture fixes: PCA to `n_pc` components is a
    linear projection, so any structure in the discarded subspace is invisible. Use `energy_distance` below
    for a full-space check.
    """
    from sklearn.decomposition import PCA
    from sklearn.metrics.pairwise import rbf_kernel
    pred_X, true_X = to_dense(pred_X), to_dense(true_X)
    rng = np.random.default_rng(seed)
    pca = PCA(n_components=min(n_pc, true_X.shape[1]), random_state=0).fit(true_X)
    A = pca.transform(pred_X[rng.choice(pred_X.shape[0], min(n, pred_X.shape[0]), replace=False)])
    B = pca.transform(true_X[rng.choice(true_X.shape[0], min(n, true_X.shape[0]), replace=False)])
    d2 = np.sum((B[:, None] - B[None, :]) ** 2, -1)
    gamma0 = 1.0 / (np.median(d2[d2 > 0]) + 1e-9)
    na, nb = A.shape[0], B.shape[0]
    tot = 0.0
    for s in scales:
        g = gamma0 * s
        Kaa, Kbb, Kab = rbf_kernel(A, A, g), rbf_kernel(B, B, g), rbf_kernel(A, B, g)
        np.fill_diagonal(Kaa, 0.0); np.fill_diagonal(Kbb, 0.0)
        tot += (Kaa.sum() / (na * (na - 1)) + Kbb.sum() / (nb * (nb - 1)) - 2 * Kab.mean())
    return float(tot / len(scales))

def variogram_score(pred_X, true_X, n_pairs=20000, n_cells=1500, p=0.5, seed=0):
    """**Is the gene-gene covariance structure right?** — the only term in the suite that constrains the joint.

    For randomly sampled gene pairs (i, j), compare E|x_i - x_j|^p between prediction and truth:

        VS = mean over pairs of ( E_pred|x_i - x_j|^p - E_true|x_i - x_j|^p )^2

    Every other expression metric here is a per-gene marginal, a 500-dim mean, or a kernel distance in a
    30-PC space, so a submission with perfect marginals and completely scrambled co-expression passes all of
    them. The variogram score is the component of the proper-scoring-rule literature designed for exactly
    that failure (the energy score is known to be weak on correlation structure). Lower is better; 0 for a
    perfect match.
    """
    A, B = to_dense(pred_X), to_dense(true_X)
    rng = np.random.default_rng(seed)
    A = A[rng.choice(A.shape[0], min(n_cells, A.shape[0]), replace=False)]
    B = B[rng.choice(B.shape[0], min(n_cells, B.shape[0]), replace=False)]
    G = A.shape[1]
    i = rng.integers(0, G, n_pairs); j = rng.integers(0, G, n_pairs)
    keep = i != j; i, j = i[keep], j[keep]
    va = (np.abs(A[:, i] - A[:, j]) ** p).mean(0)
    vb = (np.abs(B[:, i] - B[:, j]) ** p).mean(0)
    return float(((va - vb) ** 2).mean())

def skill(value, floor, ceiling, lower_is_better=False):
    """Rescale a metric to (0, 1] — bounded **by construction**, not by clipping: 0.5 = the do-nothing floor,
    1.0 = the attainable ceiling, and arbitrarily bad values compress smoothly toward 0 without ever
    reaching or crossing it.

    An earlier version of this used a linear ratio, (value-floor)/(ceiling-floor) -- unbounded below by
    design, so that a model far worse than the floor could read as skill -500% or worse. That's not a bug in
    the linear formula (dividing by a small floor-ceiling gap is exactly what makes a near-saturated metric
    like `mmd_u` swing so hard), but a weighted average of unbounded numbers is itself unbounded, which
    fights a leaderboard's basic need for a readable top-line range. This version fixes that at the root by
    using a **hyperbolic** map instead of a linear one:

        d(value)   = |value - ceiling|, signed so it's 0 at the ceiling and grows as value gets worse
        d(floor)   = |ceiling - floor|          (a fixed, metric-specific "one floor-unit" of distance)
        skill      = d(floor) / (d(floor) + d(value))     -- clipped above at 1.0 only

    At value=ceiling, d(value)=0, skill=1.0. At value=floor, d(value)=d(floor), skill=0.5. As value gets
    arbitrarily worse, d(value)->infinity and skill->0 asymptotically -- it never hits 0, so two very
    different degrees of failure (skill 0.08 vs 0.001) are still distinguishable, but neither one can pull a
    weighted average negative or unbounded. A model that beats the ceiling itself (a real, if rare,
    occurrence since the ceiling is a half-vs-half estimate, not a true optimum) is clipped to 1.0 exactly
    like the old version clipped above.

    `ceiling` must be the **attainable** ceiling (see `split_half_ceiling`), not the truth resubmitted.
    """
    if not all(np.isfinite([value, floor, ceiling])): return float("nan")
    d_floor = abs(ceiling - floor)
    if d_floor < 1e-12: return float("nan")
    d = (value - ceiling) if lower_is_better else (ceiling - value)
    denom = d_floor + d
    if denom <= 1e-9: return 1.0
    return float(min(d_floor / denom, 1.0))
