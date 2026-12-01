"""Bounded source-only OT representative control; no predictive/temporal fit.

Public entry point: select(U, q, embedding) -> canonical source row indices.
Only U['labels'], U['ids'], U['wf'] and the supplied source embedding are read.
Sinkhorn is run on <=32 x 32 source-landmark matrices, never on cell pairs.
Run this file with --synthetic for the small, reproducible correctness receipt.
"""
import os

for _thread_var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_thread_var] = '1'

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

SEED = 310  # No random sampling: seed recorded for comparison with the baseline.
MAX_PROTOTYPES = 32
MAX_ITERATIONS = 100
EPSILON = 0.2
MARGINAL_TOLERANCE = 1e-10
COVERAGE_STRENGTH = 0.5
LAST_TRACE = {}


def _distance(x, y):
    # Both inputs have already been safely standardized using source rows only.
    return np.maximum(np.sum((x - y) ** 2, axis=-1), 0.)


def _allocate(mass, caps, total):
    """Capacity-clipped proportional allocation, then stable largest remainder."""
    result = np.zeros(len(caps), dtype=float)
    free = caps > 0
    left = float(total)
    while np.any(free) and left > 0:
        ix = np.flatnonzero(free)
        m = mass[ix]
        if not np.any(m):
            m = np.ones(len(ix))
        proposal = left * (m / m.sum())
        saturated = proposal >= caps[ix]
        if not np.any(saturated):
            result[ix] = proposal
            break
        fixed = ix[saturated]
        result[fixed] = caps[fixed]
        left -= float(caps[fixed].sum())
        free[fixed] = False
    answer = np.floor(result).astype(np.int64)
    need = int(total - answer.sum())
    eligible = np.flatnonzero(answer < caps)
    order = eligible[np.argsort(-(result[eligible] - answer[eligible]), kind='stable')]
    answer[order[:need]] += 1
    if answer.sum() != total or np.any(answer > caps):
        raise RuntimeError('Prototype allocation failed')
    return answer


def _logsumexp(x, axis):
    maximum = x.max(axis=axis, keepdims=True)
    return np.squeeze(maximum + np.log(np.exp(x - maximum).sum(
        axis=axis, keepdims=True)), axis=axis)


def _sinkhorn(a, b, cost):
    """Zero marginals are removed exactly, not replaced by pseudocounts."""
    ia = np.flatnonzero(a > 0)
    ib = np.flatnonzero(b > 0)
    log_kernel = -cost[np.ix_(ia, ib)] / EPSILON
    log_a, log_b = np.log(a[ia]), np.log(b[ib])
    log_v = np.zeros(len(ib))
    for iteration in range(1, MAX_ITERATIONS + 1):
        log_u = log_a - _logsumexp(log_kernel + log_v[None, :], axis=1)
        log_v = log_b - _logsumexp(log_kernel + log_u[:, None], axis=0)
        p = np.exp(log_kernel + log_u[:, None] + log_v[None, :])
        row_error = float(np.max(np.abs(p.sum(1) - a[ia])))
        col_error = float(np.max(np.abs(p.sum(0) - b[ib])))
        if max(row_error, col_error) <= MARGINAL_TOLERANCE:
            break
    if not np.all(np.isfinite(p)) or max(row_error, col_error) > 1e-7:
        raise RuntimeError('Bounded Sinkhorn failed marginal tolerance')
    coupling = np.zeros_like(cost)
    coupling[np.ix_(ia, ib)] = p
    return coupling, dict(iterations=iteration,
                          converged=max(row_error, col_error) <= MARGINAL_TOLERANCE,
                          row_max_abs_error=row_error, column_max_abs_error=col_error,
                          row_l1_error=float(np.abs(p.sum(1) - a[ia]).sum()),
                          column_l1_error=float(np.abs(p.sum(0) - b[ib]).sum()))


def _prototypes(x, weights):
    """Deterministic numpy farthest-first landmarks, all actual source cells.

    First landmark is the largest-weight cell. Later landmarks maximize distance
    to the existing set; ties follow canonical IDs. Geometry is not quota-fitted.
    No KMeans dependency, full cell-pair matrix, or stochastic global state.
    """
    first = int(np.argmax(weights))
    indices = [first]
    nearest = _distance(x, x[first])
    labels = np.zeros(len(x), dtype=np.int64)
    while len(indices) < min(MAX_PROTOTYPES, len(x)):
        j = int(np.argmax(nearest))
        if nearest[j] <= 0:
            break
        d = _distance(x, x[j])
        closer = d < nearest
        labels[closer] = len(indices)
        nearest = np.minimum(nearest, d)
        indices.append(j)
    return np.asarray(indices, dtype=np.int64), labels


def _run(U, q, embedding):
    labels = np.asarray(U['labels'])
    ids = np.asarray(U['ids']).astype(str)
    weights = np.asarray(U['wf'], dtype=float)
    x = np.asarray(embedding, dtype=float)
    quotas = np.asarray(q)
    n = len(ids)
    if (ids.ndim != 1 or labels.shape != (n,) or weights.shape != (n,)
            or x.ndim != 2 or x.shape[0] != n or x.shape[1] == 0):
        raise ValueError('Expected aligned source rows and a nonempty embedding dimension')
    if (quotas.ndim != 1 or not np.issubdtype(quotas.dtype, np.number)
            or not np.all(np.isfinite(quotas)) or np.any(quotas < 0)
            or np.any(quotas != np.floor(quotas))):
        raise ValueError('q must contain finite nonnegative integer quotas')
    if (not np.issubdtype(labels.dtype, np.integer)
            or np.any(labels < 0) or np.any(labels >= len(quotas))):
        raise ValueError('labels must be integer state indices into q')
    if (len(set(ids.tolist())) != n or not np.all(np.isfinite(weights))
            or np.any(weights < 0) or not np.all(np.isfinite(x))):
        raise ValueError('Source IDs must be unique; embedding/weights finite, weights >= 0')
    counts = np.bincount(labels, minlength=len(quotas))
    if np.any(quotas > counts):
        raise ValueError('q exceeds source state capacity')
    quotas = quotas.astype(np.int64)
    trace = dict(method='source_landmark_sinkhorn_soft_lift_greedy', seed=SEED,
                 prototype_limit=MAX_PROTOTYPES, epsilon=EPSILON,
                 iteration_limit=MAX_ITERATIONS, coverage_strength=COVERAGE_STRENGTH,
                 source_keys_read=['labels', 'ids', 'wf'], target_used=False,
                 official_calls=0, quotas=quotas.tolist(), source_cells=n, states=[])
    out = []
    for state, quota in enumerate(quotas):
        members = np.flatnonzero(labels == state)
        members = members[np.argsort(ids[members], kind='stable')]
        if quota == 0:
            trace['states'].append(dict(state=state, capacity=len(members), quota=0,
                                        status='zero_quota', prototypes=0))
            continue
        z = x[members]
        # Rescale before centering to avoid overflow on finite, large embeddings.
        z = z / np.maximum(np.max(np.abs(z), axis=0), np.finfo(float).tiny)
        z = (z - z.mean(0)) / np.maximum(z.std(0), 0.2)
        w = weights[members].copy()
        uniform = not np.any(w)
        w = np.ones(len(w)) if uniform else w / w.max()
        w /= w.sum()
        proto, group = _prototypes(z, w)
        k = len(proto)
        caps = np.bincount(group, minlength=k)
        mass = np.bincount(group, weights=w, minlength=k)
        mass /= mass.sum()
        slots = _allocate(mass, caps, int(quota))
        b = slots / float(quota)
        raw_cost = np.stack([_distance(z[proto], p) for p in z[proto]])
        scale = max(float(raw_cost.max()), np.finfo(float).eps)
        cost = raw_cost / scale
        p, solver = _sinkhorn(mass, b, cost)
        # Lift P exactly: Pi[i,j] = (w_i / a_group(i)) * P[group(i),j].
        # This preserves both marginals up to the compressed solver residual.
        # It is a block approximation, not cell-level geometric OT.
        fraction = np.divide(w, mass[group], out=np.zeros_like(w), where=mass[group] > 0)
        used = np.zeros(len(members), dtype=bool)
        filled = np.zeros(k, dtype=np.int64)
        nearest = np.full(len(members), np.inf)
        chosen, assigned_slots = [], []
        for step in range(int(quota)):
            deficit = (step + 1) * b - filled
            deficit[filled >= slots] = -np.inf
            slot = int(np.argmax(deficit))
            coupling_score = fraction * p[group, slot]
            coupling_score[used] = 0
            peak = float(coupling_score.max())
            if peak > 0:
                coupling_score /= peak
            coverage = -np.expm1(-nearest / scale)
            utility = coupling_score + COVERAGE_STRENGTH * coverage
            utility[used] = -np.inf
            j = int(np.argmax(utility))
            chosen.append(j)
            assigned_slots.append(slot)
            used[j] = True
            filled[slot] += 1
            nearest = np.minimum(nearest, _distance(z, z[j]))
        chosen = np.asarray(chosen, dtype=np.int64)
        selected = members[chosen]
        out.extend(selected.tolist())
        lifted_row_error = float(np.max(np.abs(fraction * p.sum(1)[group] - w)))
        trace['states'].append(dict(
            state=state, capacity=len(members), quota=int(quota), status='selected',
            uniform_weight_fallback=uniform, prototypes=k,
            prototype_rows=members[proto].tolist(), prototype_ids=ids[members[proto]].tolist(),
            prototype_capacity=caps.tolist(), source_mass=mass.tolist(),
            prototype_quota=slots.tolist(), receiver_mass=b.tolist(),
            realized_slot_counts=filled.tolist(), selected_slots=assigned_slots,
            selected_rows=selected.tolist(), selected_ids=ids[selected].tolist(),
            selected_hard_cluster_counts=np.bincount(group[chosen], minlength=k).tolist(),
            coupling=p.tolist(), normalized_cost=cost.tolist(), cost_scale=scale,
            coupling_min=float(p.min()), coupling_finite=bool(np.isfinite(p).all()),
            lifted_row_max_abs_error=lifted_row_error,
            lifted_column_max_abs_error=float(np.max(np.abs(p.sum(0) - b))),
            **solver))
    rows = np.asarray(out, dtype=np.int64)
    rows = rows[np.argsort(ids[rows], kind='stable')]  # common.core.canonical convention
    if (len(rows) != int(quotas.sum()) or len(np.unique(rows)) != len(rows)
            or not np.array_equal(np.bincount(labels[rows], minlength=len(quotas)), quotas)):
        raise RuntimeError('Selection failed exact quota/uniqueness contract')
    trace['selected_count'] = len(rows)
    trace['selected_ids_sha256'] = hashlib.sha256(
        json.dumps(ids[rows].tolist(), ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    return rows, trace


def select(U, q, embedding):
    """Select unique real source rows with exactly q[s] cells per state.

    q is fixed by the caller. Invalid capacity/weights/IDs raise ValueError.
    All-zero weights in a state explicitly fall back to uniform source mass.
    Per-prototype quotas are receiver slots; soft OT may draw their cells from
    other source clusters. Ties and the returned order use source IDs.
    """
    LAST_TRACE.clear()
    with threadpool_limits(limits=1):
        rows, trace = _run(U, q, embedding)
    LAST_TRACE.update(trace)
    return rows


def select_with_trace(U, q, embedding):
    rows = select(U, q, embedding)
    return rows, copy.deepcopy(LAST_TRACE)


def _synthetic():
    """Small correctness/negative controls only. Does not import official loaders."""
    import datetime
    import time
    from threadpoolctl import threadpool_info

    started = time.monotonic()
    rng = np.random.default_rng(SEED)
    counts = np.array([89, 77, 63, 22])
    labels = np.repeat(np.arange(len(counts)), counts)
    x = rng.normal(size=(len(labels), 5))
    x[:, 0] += (np.arange(len(labels)) % 4) * 2.5
    w = rng.lognormal(0., 1.1, len(labels))
    U = dict(labels=labels, ids=np.array([f'syn_{i:04d}' for i in rng.permutation(len(labels))]), wf=w)
    q = np.array([25, 21, 17, 0])
    assert len(labels) < 300 and q.sum() < 100
    checks = []

    def check(name, condition):
        assert bool(condition), name
        checks.append(name)
        print('PASS', name, flush=True)

    rows, trace = select_with_trace(U, q, x)
    check('exact_state_quota', np.array_equal(np.bincount(labels[rows], minlength=4), q))
    check('unique_real_rows_and_ids', len(set(rows.tolist())) == len(set(U['ids'][rows])) == q.sum()
          and np.all((rows >= 0) & (rows < len(labels))))
    check('canonical_ids', np.array_equal(U['ids'][rows], np.sort(U['ids'][rows])))
    again, trace_again = select_with_trace(U, q, x)
    check('bitwise_determinism', np.array_equal(rows, again) and trace == trace_again)
    active = [s for s in trace['states'] if s['quota']]
    for s in active:
        p = np.asarray(s['coupling'])
        check(f"state_{s['state']}_capacity_slots", np.array_equal(s['prototype_quota'], s['realized_slot_counts'])
              and np.all(np.array(s['prototype_quota']) <= np.array(s['prototype_capacity'])))
        check(f"state_{s['state']}_finite_nonnegative_marginals", np.isfinite(p).all() and (p >= 0).all()
              and np.max(np.abs(p.sum(1) - s['source_mass'])) < 1e-8
              and np.max(np.abs(p.sum(0) - s['receiver_mass'])) < 1e-8
              and s['lifted_row_max_abs_error'] < 1e-8)
        check(f"state_{s['state']}_bounded_real_prototypes", s['prototypes'] <= 32
              and s['iterations'] <= 100
              and np.all(labels[s['prototype_rows']] == s['state']))
    check('empty_selection', len(select(U, np.zeros(4, dtype=int), x)) == 0)
    all_rows = select(U, counts, x)
    check('full_capacity_selection', len(all_rows) == len(labels) and len(set(all_rows)) == len(labels))
    permutation = rng.permutation(len(labels))
    up = {k: v[permutation] for k, v in U.items()}
    perm_rows = select(up, q, x[permutation])
    check('input_row_permutation_equivariance', np.array_equal(U['ids'][rows], up['ids'][perm_rows]))
    before = (x.copy(), w.copy(), labels.copy(), U['ids'].copy(), q.copy())
    select(U, q, x)
    check('inputs_not_mutated', all(np.array_equal(a, b) for a, b in
          zip(before, (x, w, labels, U['ids'], q))))

    def rejects(name, u, quota, z):
        try:
            select(u, quota, z)
        except ValueError:
            check(name, True)
        else:
            raise AssertionError(name)

    rejects('over_capacity_rejected', U, np.array([90, 0, 0, 0]), x)
    rejects('fractional_quota_rejected', U, np.array([1.5, 0, 0, 0]), x)
    rejects('negative_weights_rejected', dict(U, wf=-w), q, x)
    rejects('nan_embedding_rejected', U, q, x * np.nan)
    duplicate = U['ids'].copy()
    duplicate[1] = duplicate[0]
    rejects('duplicate_ids_rejected', dict(U, ids=duplicate), q, x)
    zeros, zero_trace = select_with_trace(dict(U, wf=np.zeros(len(w))), q, x)
    check('zero_weight_uniform_fallback', len(zeros) == q.sum() and all(
        s['uniform_weight_fallback'] for s in zero_trace['states'] if s['quota']))
    identical, identical_trace = select_with_trace(U, q, np.zeros_like(x))
    check('identical_coordinates_single_prototype', len(identical) == q.sum() and all(
        s['prototypes'] == 1 for s in identical_trace['states'] if s['quota']))
    extreme_w = np.zeros(len(w))
    for state in range(4):
        ix = np.flatnonzero(labels == state)
        extreme_w[ix[:2]] = [1e300, 1e-200]
    extreme, extreme_trace = select_with_trace(dict(U, wf=extreme_w), q, x)
    check('sparse_extreme_weights_stable', len(extreme) == q.sum() and all(
        s['coupling_finite'] for s in extreme_trace['states'] if s['quota']))

    class SourceOnly(dict):
        def __getitem__(self, key):
            if key not in ('labels', 'ids', 'wf'):
                raise AssertionError('Unexpected source key read: ' + key)
            return super().__getitem__(key)

    check('negative_control_unrelated_fields_ignored', np.array_equal(rows, select(
        SourceOnly(U, irrelevant=object()), q, x)))
    changed_w = w.copy()
    for state in range(4):
        ix = np.flatnonzero(labels == state)
        changed_w[ix] = w[ix[::-1]]
    weighted_control = select(dict(U, wf=changed_w), q, x)
    check('source_weight_sensitivity', set(weighted_control) != set(rows))
    original_solver = globals()['_sinkhorn']
    try:
        globals()['_sinkhorn'] = lambda a, b, c: original_solver(a, b, np.zeros_like(c))
        no_cost, independent_trace = select_with_trace(U, q, x)
    finally:
        globals()['_sinkhorn'] = original_solver
    check('negative_control_zero_cost_changes_selection', set(no_cost) != set(rows))
    check('zero_cost_independent_coupling', all(np.allclose(
        s['coupling'], np.outer(s['source_mass'], s['receiver_mass']), atol=1e-9)
        for s in independent_trace['states'] if s['quota']))
    original_coverage = globals()['COVERAGE_STRENGTH']
    try:
        globals()['COVERAGE_STRENGTH'] = 0.
        no_coverage = select(U, q, x)
    finally:
        globals()['COVERAGE_STRENGTH'] = original_coverage
    check('negative_control_no_coverage_changes_selection', set(no_coverage) != set(rows))
    rows_again = select(U, q, x)
    check('controls_restore_original_selection', np.array_equal(rows, rows_again))
    with threadpool_limits(limits=1):
        pools = threadpool_info()
        check('blas_one_thread', all(p['num_threads'] == 1 for p in pools))
    report = dict(
        status='PASS', evidence_class='SYNTHETIC_CORRECTNESS_ONLY',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_file_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        reproduce='OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 '
                  'NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 '
                  '/home/share/huadjyin/home/c-zhaochenyu/miniforge3/envs/nicheflow/bin/python '
                  '-B src/ot_selection.py --synthetic',
        seed=SEED, cells=len(labels), dimensions=x.shape[1], quotas=q.tolist(),
        selected=len(rows), checks=checks, checks_passed=len(checks),
        max_row_marginal_error=max(s['row_max_abs_error'] for s in active),
        max_column_marginal_error=max(s['column_max_abs_error'] for s in active),
        max_lifted_row_marginal_error=max(s['lifted_row_max_abs_error'] for s in active),
        max_iterations=max(s['iterations'] for s in active),
        controls=dict(weight_swap_symmetric_difference=len(set(rows) ^ set(weighted_control)),
                      zero_cost_symmetric_difference=len(set(rows) ^ set(no_cost)),
                      no_coverage_symmetric_difference=len(set(rows) ^ set(no_coverage))),
        method=dict(prototypes='<=32 actual-source farthest-first numpy landmarks per state',
                    source_mass='normalized wf summed in nearest-landmark source partitions',
                    receiver_mass='fixed q, capacity-clipped largest-remainder prototype slots / q',
                    objective='min <P,C> + epsilon sum(P*(log(P)-1)), P1=a, P^T1=b',
                    cost='squared source-standardized landmark distance / maximum landmark distance',
                    entropy_epsilon=EPSILON, lift='Pi[i,j]=wf_normalized[i]/a[group[i]]*P[group[i],j]',
                    greedy='normalized available lifted coupling + 0.5*(1-exp(-nearest_selected_d2/cost_scale))',
                    slot_order='largest proportional deficit; ties by prototype order',
                    zero_mass='exact zero rows; state with all wf=0 explicitly uniform',
                    memory='O(N*d + N + K^2), K<=32; no N-by-N coupling',
                    time='O(N*K*d + 100*K^2 + q*N*d) per active state'),
        assumptions=['embedding is caller-provided, legitimate source-only and aligned to U',
                     'q fixed externally, integer state labels index q, unique source IDs',
                     'wf finite nonnegative; zero-state-mass fallback is recorded'],
        limitations=['block-lifted prototype OT is not exact cell-level geometric OT',
                     'greedy coverage is heuristic; no global discrete OT optimum guarantee',
                     'prototype slot counts need not equal selected hard-cluster counts',
                     'floating-point underflow may erase negligible weight ratios',
                     'synthetic correctness gives no DES/DCS/MMD/CSS improvement evidence',
                     'embedding provenance cannot be verified from numeric input alone'],
        references=dict(wot='local public text contains only documentation link',
                        moscot='local public text is 404: Not Found; no method evidence',
                        ott='local public README: entropic discrete Sinkhorn idea only',
                        geomloss='local public text: geometric point-cloud losses; no solver detail',
                        reproduction_claim=False),
        real_data_run=False, target_reads=0, official_calls=0, installations=0,
        gate='Real OT deferred to main controller; representative control must protect DES/DCS '
             'and improve MMD/CSS before considering a real OT run.',
        threadpools=pools, numpy_version=np.__version__,
        elapsed_seconds=time.monotonic() - started, trace=trace)
    destination = Path(__file__).resolve().parents[1] / 'evidence/OT_METHOD_AND_SYNTHETIC.json'
    with destination.open('x') as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps({k: report[k] for k in ('status', 'cells', 'selected', 'checks_passed',
          'max_row_marginal_error', 'max_column_marginal_error', 'max_iterations', 'controls')},
          sort_keys=True), flush=True)


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    if sys.argv[1:] != ['--synthetic']:
        raise SystemExit('Usage: python -B src/ot_selection.py --synthetic')
    _synthetic()
