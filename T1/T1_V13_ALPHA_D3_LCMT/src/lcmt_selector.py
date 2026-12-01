"""Bounded source-cell selection; NumPy only, with no data access or fitting.

``select(U, baseline_rows, scores, eligible, budget_fraction, method, seed=1301)``
accepts source-length ``U['labels']`` (integer fine states), ``U['ids']``
(unique source-cell IDs), and ``U['wf']`` (finite baseline weights). All score
directions, including controls, are supplied by the caller. Higher scores are
preferred; this module makes no biological direction or improvement claim.

The input baseline size is preserved (3000 in production; small synthetic
baselines are supported). Output slots retain their baseline fine state.
Only eligible baseline cells and eligible, originally unselected cells may be
exchanged. Each state permits at most floor(fraction * original quota) swaps.
Equal scores never justify a swap. Inputs are never mutated.

M1 / REWEIGHT greedily exchanges lowest scores for highest scores, breaking
ties with original wf (higher is preferred), then source row (lower preferred).

M2 / STRATIFIED uses five per-state source score-quantile bins, fit solely to
eligible source scores. Ties stay together; duplicate quantile edges may leave
empty bins. Its fixed target is (1-f)*p + f*shift_one_bin(p), where p is the
eligible source bin occupancy and top-bin mass remains at the top. Swaps must
strictly improve squared occupancy error, increase score, and advance exactly
one bin. Each originally occupied lower/middle bin (0..2) retains at least one
cell, and their combined baseline count cannot decrease. The target is soft:
coverage, budget and gain constraints take priority. This is a predeclared
gentle-shift policy, NOT a past-to-origin empirically calibrated distribution.
No temporal calibration inputs are available in this interface.

Both methods are deterministic. ``seed`` is recorded for caller provenance;
there is no random sorting or global RNG use. Trace contains JSON-compatible
policy details, per-state quotas/budgets, and exact accepted exchanges.
"""

import numpy as np


def _integer_vector(value, name):
    a = np.asarray(value)
    if a.ndim != 1 or a.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a one-dimensional integer array")
    return a


def _validate(U, baseline_rows, scores, eligible, budget_fraction, method, seed):
    labels = _integer_vector(U["labels"], "U['labels']")
    n = labels.size
    ids = np.asarray(U["ids"])
    wf = np.asarray(U["wf"], dtype=float)
    scores = np.asarray(scores, dtype=float)
    eligible = np.asarray(eligible)
    if ids.ndim != 1 or ids.size != n or np.unique(ids).size != n:
        raise ValueError("U['ids'] must contain one unique ID per source row")
    if wf.shape != (n,) or not np.isfinite(wf).all():
        raise ValueError("U['wf'] must be a finite source-length vector")
    if scores.shape != (n,) or not np.isfinite(scores).all():
        raise ValueError("scores must be a finite source-length vector")
    if eligible.shape != (n,) or eligible.dtype.kind != "b":
        raise ValueError("eligible must be a source-length boolean vector")
    rows = _integer_vector(baseline_rows, "baseline_rows")
    if np.any(rows < 0) or np.any(rows >= n):
        raise ValueError("baseline_rows contains an out-of-range row")
    if np.unique(rows).size != rows.size:
        raise ValueError("baseline_rows must be unique")
    fraction = float(budget_fraction)
    if not np.isfinite(fraction) or not 0 <= fraction <= 0.10:
        raise ValueError("budget_fraction must be between 0 and 0.10")
    aliases = {"M1": "M1", "REWEIGHT": "M1", "M1_REWEIGHT": "M1",
               "M2": "M2", "STRATIFIED": "M2", "M2_STRATIFIED": "M2"}
    method = aliases.get(str(method).upper())
    if method is None:
        raise ValueError("method must be M1/REWEIGHT or M2/STRATIFIED")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)):
        raise ValueError("seed must be an integer")
    return labels, wf, rows.astype(np.intp, copy=True), scores, eligible, fraction, method


def _best(rows, scores, wf):
    return rows[np.lexsort((rows, -wf[rows], -scores[rows]))]


def _worst(rows, scores, wf):
    return rows[np.lexsort((-rows, wf[rows], scores[rows]))]


def _quantile_bins(source_rows, scores):
    # searchsorted keeps equal scores in the same bin even at repeated edges.
    edges = np.quantile(scores[source_rows], [0.2, 0.4, 0.6, 0.8], method="linear")
    return edges, np.searchsorted(edges, scores, side="right")


def select(U, baseline_rows, scores, eligible, budget_fraction, method, seed=1301, *, exchange_mask=None):
    """Return ``(rows, trace)``; rows indexes U in baseline slot order.

    An ineligible source row cannot enter or leave the baseline. The per-state
    budget denominator is the entire original quota, not its eligible subset.
    Nonfinite scores/weights and invalid source IDs are rejected explicitly.
    """
    labels, wf, baseline, scores, eligible, fraction, method = _validate(
        U, baseline_rows, scores, eligible, budget_fraction, method, seed)
    if exchange_mask is None:
        exchange_mask=np.ones(labels.size,dtype=bool)
    else:
        exchange_mask=np.asarray(exchange_mask)
        if exchange_mask.shape!=(labels.size,) or exchange_mask.dtype.kind!='b':
            raise ValueError('exchange_mask must be a source-length boolean vector')
    rows = baseline.copy()
    selected = np.zeros(labels.size, dtype=bool)
    selected[baseline] = True
    trace = {
        "method": method, "seed": int(seed), "budget_fraction": fraction,
        "n_baseline": int(baseline.size), "n_selected": int(baseline.size),
        "n_swaps": 0, "states": [], "swaps": [],
        "score_policy": "higher caller-supplied score; strictly positive gains only",
        "tie_break": "original wf descending, then source row ascending",
        "direction_evidence": False, "empirically_calibrated": False,
        "calibration": "none; no past-to-origin calibration supplied",
        "target_policy": ("(1-f)*eligible_source_occupancy + f*one_bin_shift; "
                          "adjacent promotions; lower/middle coverage protected"
                          if method == "M2" else None),
    }
    for state in np.unique(labels[baseline]):
        slots = np.flatnonzero(labels[baseline] == state)
        original = baseline[slots]
        quota = int(original.size)
        budget = int(np.floor(fraction * quota))
        candidates = np.flatnonzero((labels == state) & eligible & exchange_mask & ~selected)
        removable = original[eligible[original] & exchange_mask[original]]
        report = {"label": int(state), "quota": quota, "budget": budget,
                  "n_swaps": 0, "eligible_baseline": int(removable.size),
                  "eligible_candidates": int(candidates.size)}
        trace["states"].append(report)
        if budget == 0 or candidates.size == 0 or removable.size == 0:
            report["stop_reason"] = "zero_budget_or_no_eligible_exchange"
            continue
        slot_by_row = {int(row): int(slot) for row, slot in zip(original, slots)}
        if method == "M1":
            outgoing = _worst(removable, scores, wf)
            incoming = _best(candidates, scores, wf)
            pairs = []
            for old, new in zip(outgoing[:budget], incoming[:budget]):
                if scores[new] <= scores[old]:
                    break
                pairs.append((int(old), int(new)))
            report["stop_reason"] = ("budget_exhausted" if len(pairs) == budget
                                     else "no_more_positive_eligible_gains")
        else:
            source = np.flatnonzero((labels == state) & eligible)
            edges, bins = _quantile_bins(source, scores)
            source_counts = np.bincount(bins[source], minlength=5)
            p = source_counts / source.size
            shifted = np.r_[0.0, p[:-1]]
            shifted[-1] += p[-1]
            target = quota * ((1.0 - fraction) * p + fraction * shifted)
            before = np.bincount(bins[original], minlength=5)
            counts = before.copy()
            coverage_floor = (before[:3] > 0).astype(int)
            lower_mid_floor = int(before[:3].sum())
            outgoing = [_worst(removable[bins[removable] == b], scores, wf)
                        for b in range(5)]
            incoming = [_best(candidates[bins[candidates] == b], scores, wf)
                        for b in range(5)]
            used_out = np.zeros(5, dtype=int)
            used_in = np.zeros(5, dtype=int)
            pairs = []
            loss_before = float(np.square(counts - target).sum())
            for _ in range(budget):
                choices = []
                for b in range(4):
                    if used_out[b] == outgoing[b].size or used_in[b + 1] == incoming[b + 1].size:
                        continue
                    if b < 3 and counts[b] <= coverage_floor[b]:
                        continue
                    if b == 2 and counts[:3].sum() <= lower_mid_floor:
                        continue
                    old = int(outgoing[b][used_out[b]])
                    new = int(incoming[b + 1][used_in[b + 1]])
                    if scores[new] <= scores[old]:
                        continue
                    # Squared-error improvement from moving one count b -> b+1.
                    improvement = 2 * ((counts[b] - target[b])
                                       - (counts[b + 1] - target[b + 1]) - 1)
                    if improvement <= 1e-12:
                        continue
                    # Prioritize occupancy fit, then maturity gain, then wf.
                    key = (float(improvement), float(scores[new] - scores[old]),
                           float(wf[new]), -float(wf[old]), -new, old)
                    choices.append((key, b, old, new))
                if not choices:
                    break
                _, b, old, new = max(choices)
                pairs.append((old, new))
                used_out[b] += 1
                used_in[b + 1] += 1
                counts[b] -= 1
                counts[b + 1] += 1
            report.update({
                "bin_edges": edges.tolist(), "source_bin_counts": source_counts.tolist(),
                "target_bin_counts": target.tolist(), "baseline_bin_counts": before.tolist(),
                "selected_bin_counts": counts.tolist(),
                "lower_mid_bin_coverage_floor": coverage_floor.tolist(),
                "lower_mid_total_floor": lower_mid_floor,
                "occupancy_loss_before": loss_before,
                "occupancy_loss_after": float(np.square(counts - target).sum()),
                "stop_reason": ("budget_exhausted" if len(pairs) == budget else
                                "no_positive_adjacent_occupancy_gain_with_coverage"),
            })
        for old, new in pairs:
            slot = slot_by_row[old]
            rows[slot] = new
            exchange = {"label": int(state), "slot": slot,
                        "old_row": old, "new_row": new,
                        "score_gain": float(scores[new] - scores[old])}
            if method == "M2":
                exchange.update({"old_bin": int(bins[old]), "new_bin": int(bins[new])})
            trace["swaps"].append(exchange)
        report["n_swaps"] = len(pairs)
        trace["n_swaps"] += len(pairs)
    # These invariant checks are cheap and independent of method policy.
    if np.unique(rows).size != baseline.size or not np.array_equal(labels[rows], labels[baseline]):
        raise AssertionError("selector violated uniqueness or exact fine-state slot quotas")
    changed = rows != baseline
    if not (eligible[baseline[changed]].all() and eligible[rows[changed]].all()):
        raise AssertionError("selector exchanged an ineligible cell")
    if not (exchange_mask[baseline[changed]].all() and exchange_mask[rows[changed]].all()):
        raise AssertionError('selector exchanged a cell outside the frozen frontier')
    return rows, trace
