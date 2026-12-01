"""Fixed-capacity, source-only conditional moment transport.

Callers MUST hold core.numeric_lock() during fit/generate.  No target loader,
evaluator, optimizer or external expression data is imported here.
"""
import hashlib
import numpy as np
from scipy import sparse
import core

FEATURES = 2000
RANK = 8
PER_STATE = 128
SHRINK = 64.0
STRENGTH = 0.5
_CACHE = {}


def _dense(x):
    return x.toarray().astype(np.float64) if sparse.issparse(x) else np.asarray(x, dtype=np.float64)


def _spd(a, floor=1e-4):
    e, v = np.linalg.eigh((a + a.T) / 2)
    return (v * np.maximum(e, floor)) @ v.T


def _power(a, p):
    e, v = np.linalg.eigh(_spd(a))
    return (v * e**p) @ v.T


def _moments(a, basis, sd):
    mu = a.mean(0)
    var = a.var(0, ddof=1) if len(a) > 1 else np.zeros(a.shape[1])
    z = ((a - mu) / sd) @ basis.T
    cov = z.T @ z / max(len(a) - 1, 1)
    # A fixed 10% isotropic ridge stabilizes rare-state program covariance.
    cov = .9 * cov + .1 * np.eye(len(basis)) * max(float(np.trace(cov)) / len(basis), .05)
    return mu, var, _spd(cov)


def _take(matrix, labels, name, parent, rng):
    if parent:
        rows = np.flatnonzero(np.asarray([core.parent_of(str(s)) == name for s in labels]))
    else:
        rows = np.flatnonzero(labels == name)
    count = len(rows)
    if count > PER_STATE:
        rows = np.sort(rng.choice(rows, PER_STATE, replace=False))
    return rows, count


def fit(window, training_rows=None, seed=1729):
    """Estimate 2k features/rank8 using origin and earlier official data only.

    training_rows restricts origin rows for the held-out source realization
    diagnostic; the complete earlier stage remains a legitimate prior.
    Caller holds the shared V7 numerical lock.
    """
    if window not in core.WINDOWS:
        raise ValueError(window)
    origin = core.WINDOWS[window]['origin']
    past = {8.5: None, 9.5: 8.5, 10.5: 9.5}[origin]
    core.assert_cutoff(origin, window)
    xo, lo, io, bo = core.official(origin)
    lo = np.asarray(lo, str)
    if training_rows is None:
        rows = np.arange(xo.shape[0])
    else:
        rows = np.asarray(training_rows, np.int64)
    tx, tl = xo[rows], lo[rows]
    assert xo.shape[1] == 32285 and len(rows) > 32
    mu = np.asarray(tx.mean(0)).ravel()
    if sparse.issparse(tx):
        vv = np.asarray(tx.multiply(tx).mean(0)).ravel() - mu**2
    else:
        vv = np.var(tx, axis=0)
    # Feature selection is frozen from origin training rows; no target ranks.
    features = np.sort(np.argsort(-vv, kind='stable')[:FEATURES]).astype(np.int32)
    rng = np.random.default_rng(seed)
    basis_rows = np.sort(rng.choice(len(rows), min(2048, len(rows)), replace=False))
    a = _dense(tx[basis_rows][:, features])
    center = a.mean(0)
    scale = np.maximum(a.std(0, ddof=1), .1)
    z = (a - center) / scale
    # Randomized range finder, one power iteration, rank8 with 8 oversamples.
    omega = rng.standard_normal((len(features), RANK + 8))
    q, _ = np.linalg.qr(z @ omega, mode='reduced')
    q, _ = np.linalg.qr(z @ (z.T @ q), mode='reduced')
    _, _, vt = np.linalg.svd(q.T @ z, full_matrices=False)
    basis = vt[:RANK]
    xp = lp = None
    bindings = {str(origin): bo}
    if past is not None:
        core.assert_cutoff(past, window)
        xp, lp, _, bp = core.official(past)
        lp = np.asarray(lp, str)
        bindings[str(past)] = bp
    fine = sorted(set(tl))
    parents = sorted({core.parent_of(str(s)) for s in fine})
    groups, mapping = {}, {}
    for parent, names in ((True, parents), (False, fine)):
        for name in names:
            ro, no = _take(tx, tl, name, parent, rng)
            rp, npast = _take(xp, lp, name, parent, rng) if xp is not None else (np.empty(0, int), 0)
            if not parent and (no < 48 or (past is not None and npast < 24)):
                mapping[name] = 'parent:' + core.parent_of(name)
                continue
            if no == 0:
                continue
            aa = _dense(tx[ro][:, features])
            mo, vo, _ = _moments(aa, basis, scale)
            sd = np.sqrt(np.maximum(vo, .025))
            mo, vo, co = _moments(aa, basis, sd)
            if len(rp) >= 8:
                ap = _dense(xp[rp][:, features])
                mp, vp, cp = _moments(ap, basis, sd)
                reliability = min(len(aa), len(ap)) / (min(len(aa), len(ap)) + SHRINK)
                drift = np.clip(STRENGTH * reliability * (mo - mp), -.20, .20)
                ratio = np.exp(np.clip(STRENGTH * reliability * .5 * np.log((vo + .025) / (vp + .025)), np.log(.8), np.log(1.25)))
                # Extrapolate covariance in the ORIGIN-whitened program frame.
                # This preserves positive definiteness and bounds spectrum.
                root, invroot = _power(co, .5), _power(co, -.5)
                previous = _spd(invroot @ cp @ invroot)
                ev, evec = np.linalg.eigh(previous)
                forward_ev = np.exp(np.clip(-STRENGTH * reliability * np.log(ev), np.log(.67), np.log(1.5)))
                ct = _spd(root @ ((evec * forward_ev) @ evec.T) @ root)
                transport = invroot @ _power(root @ ct @ root, .5) @ invroot
            else:
                reliability = 0.
                drift, ratio = np.zeros_like(mo), np.ones_like(mo)
                cp, ct, transport = co.copy(), co.copy(), np.eye(RANK)
            key = ('parent:' if parent else 'fine:') + name
            groups[key] = dict(mu=mo, var=vo, sd=sd, drift=drift, ratio=ratio,
                cov_origin=co, cov_past=cp, cov_target=ct, transport=transport,
                n_origin=no, n_past=npast, sampled_origin=len(ro), sampled_past=len(rp), reliability=reliability)
            if not parent:
                mapping[name] = key
    model = dict(window=window, origin=origin, past=past, features=features, basis=basis,
        center=center, scale=scale, groups=groups, mapping=mapping, bindings=bindings,
        training_rows=rows, training_ids_sha256=hashlib.sha256(''.join(np.asarray(io, str)[rows]).encode()).hexdigest(),
        feature_sha256=hashlib.sha256(features.tobytes()).hexdigest(), seed=seed,
        policy=dict(features=FEATURES, rank=RANK, per_state=PER_STATE, shrink=SHRINK,
                    strength=STRENGTH, mean_drift_clip=.20, sd_ratio_bounds=[.8,1.25], program_eigen_bounds=[.67,1.5]))
    if training_rows is None:
        _CACHE[window] = model
    return model


def _source(window, source):
    if isinstance(source, dict):
        x = source['x']
        labels = np.asarray(source['labels'], str)
        rows = source.get('rows')
    elif np.ndim(source) == 1:
        x0, labels0, _, _ = core.official(core.WINDOWS[window]['origin'])
        rows = np.asarray(source, np.int64)
        x, labels = x0[rows], np.asarray(labels0, str)[rows]
    else:
        raise TypeError('source must be 1D official origin row indices or dict(x=selected_matrix, labels=raw_state_names)')
    assert x.shape == (len(labels), 32285)
    return x, labels, rows


def generate(window, source, desired_mean=None, seed=0, variant='D1', model=None):
    """Return (float32 n x 32285 logCP10K, JSON-safe trace).

    source row indices refer to official(window.origin), or pass a selected
    matrix with RAW state names as dict(x=...,labels=...).  desired_mean may
    be a 32285-vector of log-expression means or a dict of raw-state vectors.
    Only the 2000 frozen selected features change. Caller holds numeric_lock.
    """
    if variant not in ('D1','D2','IDENTITY'):
        raise ValueError(variant)
    x, labels, rows = _source(window, source)
    out = _dense(x).astype(np.float32)
    if variant == 'IDENTITY':
        return out, dict(variant=variant, window=window, rows=len(out),
            source_only=True, exact_identity=True, seed=int(seed))
    model = model if model is not None else (_CACHE.get(window) or fit(window))
    assert model['window'] == window
    f, basis = model['features'], model['basis']
    state_traces = []
    original = out[:, f].astype(float)
    for state in sorted(set(labels)):
        rr = np.flatnonzero(labels == state)
        key = model['mapping'].get(state, 'parent:' + core.parent_of(state))
        if key not in model['groups']:
            state_traces.append(dict(state=state, cells=len(rr), status='UNSUPPORTED_IDENTITY'))
            continue
        g = model['groups'][key]
        a = original[rr]
        positive = a > 0
        residual = a - g['mu']
        if variant == 'D1':
            proposed = g['mu'] + g['drift'] + residual * g['ratio']
        else:
            z = residual / g['sd']
            programs = z @ basis.T
            # Gaussian copula/program transport acts on the existing residuals;
            # preserve the orthogonal residual then impose gene diagonal drift.
            zp = z + (programs @ g['transport'].T - programs) @ basis
            proposed = g['mu'] + g['drift'] + zp * g['sd'] * g['ratio']
        proposed = np.where(positive, np.maximum(proposed, 1e-7), 0.)
        if desired_mean is not None:
            dm = desired_mean[state] if isinstance(desired_mean, dict) and state in desired_mean else desired_mean
            if not isinstance(dm, dict):
                dm = np.asarray(dm, float)
                if dm.shape != (32285,):
                    raise ValueError('desired_mean must give full-panel log-expression means')
                gain = np.clip(dm[f] / np.maximum(proposed.mean(0), 1e-6), .5, 2.)
                proposed *= gain
        out[np.ix_(rr, f)] = proposed.astype(np.float32)
        state_traces.append(dict(state=state, group=key, cells=len(rr),
            n_origin=g['n_origin'], n_past=g['n_past'], reliability=g['reliability'],
            mean_drift_L2=float(np.linalg.norm(g['drift'])),
            sd_ratio_median=float(np.median(g['ratio'])),
            program_transport_distance=float(np.linalg.norm(g['transport']-np.eye(RANK)))))
    # Preserve unselected values bit-for-bit and preserve each source selected
    # gene's zero. Allocate the same selected-panel linear mass per source row.
    # Full-row CP10K and untouched genes can therefore coexist.
    max_row_error = 0.
    for i in range(0, len(out), 128):
        old = _dense(x[i:i+128])
        old_linear = np.expm1(old)
        selected_mass = np.expm1(old[:, f]).sum(1)
        rest_mass = old_linear.sum(1) - selected_mass
        target_mass = np.maximum(10000. - rest_mass, 0.)
        lin = np.expm1(out[i:i+128, f].astype(float))
        denom = lin.sum(1)
        gains = np.divide(target_mass, denom, out=np.ones_like(denom), where=denom>0)
        out[i:i+128, f] = np.log1p(lin * gains[:,None]).astype(np.float32)
        actual = np.expm1(out[i:i+128].astype(float)).sum(1)
        max_row_error = max(max_row_error, float(np.max(np.abs(actual-10000.))))
    assert np.isfinite(out).all() and np.min(out) >= 0
    assert np.array_equal(out[:, f] == 0, original == 0)
    trace = dict(variant=variant, window=window, seed=int(seed), rows=len(out),
        source_only=True, target_read=False, biological_independence='UNVERIFIED',
        policy=model['policy'], feature_sha256=model['feature_sha256'],
        training_ids_sha256=model['training_ids_sha256'],
        bindings=model['bindings'], CP10K_max_abs_error=max_row_error,
        selected_zero_pattern_preserved=True, unselected_genes_bitwise_preserved=True,
        projection_caveat='Zero-support and selected-mass projection can attenuate prescribed moments and covariance; diagnostic reports achieved realization.',
        conditional_groups=state_traces)
    return out, trace


def generate_d1(window, source, desired_mean=None, seed=0, **kwargs):
    return generate(window, source, desired_mean, seed, variant='D1', **kwargs)


def generate_d2(window, source, desired_mean=None, seed=0, **kwargs):
    return generate(window, source, desired_mean, seed, variant='D2', **kwargs)


def generate_identity(window, source, desired_mean=None, seed=0, **kwargs):
    return generate(window, source, desired_mean, seed, variant='IDENTITY', **kwargs)
