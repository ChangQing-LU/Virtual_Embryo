"""Verbatim V5 pure pseudobulk/DCS dependencies; provenance.json records source."""
import numpy as np
from scipy import sparse

def to_dense(X): return X.toarray() if sparse.issparse(X) else np.asarray(X)

def pseudobulk(X): return np.asarray(to_dense(X).mean(0)).ravel()

def _ranks(v):
    from scipy.stats import rankdata
    return rankdata(np.asarray(v, float))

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
