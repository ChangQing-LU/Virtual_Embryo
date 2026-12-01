"""Numerical functions extracted unchanged; provenance is recorded in SOURCES.json."""
import numpy as np
from scipy.special import softmax
from .allocation import apportion
from .labels import OFFICIAL_BROAD

def broad_labels(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) == 0 or any(not str(x).strip() for x in labels):
        raise ValueError("Expected nonempty one-dimensional state labels")
    # Unassessed labels retain individual identity/mass; never infer a new lineage.
    return np.array([OFFICIAL_BROAD[s] if s in OFFICIAL_BROAD else f"unmapped:{s}" for s in labels])

def forecast_composition(previous_labels, latest_labels, parameters, *, elapsed_days=1., horizon_days=1.):
    if not np.isfinite([elapsed_days, horizon_days]).all() or elapsed_days <= 0 or horizon_days <= 0:
        raise ValueError("Invalid source interval or forecast horizon")
    previous = broad_labels(previous_labels)
    latest = broad_labels(latest_labels)
    states, counts = np.unique(latest_labels, return_counts=True)
    state_groups = broad_labels(states)
    groups = np.unique(np.concatenate([previous, latest]))
    old_counts = np.array([np.count_nonzero(previous == g) for g in groups])
    new_counts = np.array([np.count_nonzero(latest == g) for g in groups])
    p = new_counts / len(latest)
    forecast = p.copy()
    supported = ((old_counts >= parameters["minimum_cells"]) & (new_counts >= parameters["minimum_cells"])
                 & np.array([g in set(OFFICIAL_BROAD.values()) for g in groups]))
    step = np.zeros(len(groups))
    effective_cells = 0
    if supported.sum() >= 2:
        # Equal smoothing strength in both stages: a larger cell sample alone
        # must not create a developmental trend from identical proportions.
        effective_cells = int(min(old_counts[supported].sum(), new_counts[supported].sum()))
        left = np.log(old_counts[supported] / old_counts[supported].sum() * effective_cells + parameters["pseudocount"])
        right = np.log(new_counts[supported] / new_counts[supported].sum() * effective_cells + parameters["pseudocount"])
        velocity = ((right - right.mean()) - (left - left.mean())) / elapsed_days
        clipped = np.clip(velocity, -parameters["max_log_ratio_change"], parameters["max_log_ratio_change"])
        step[supported] = parameters["strength"] * min(horizon_days, parameters["maximum_horizon_days"]) * clipped
        if np.any(step[supported]):
            # Anchor at the UNSMOOTHED source. Zero strength/trend is exact identity.
            forecast[supported] = p[supported].sum() * softmax(np.log(p[supported]) + step[supported])
    source_probability = counts / counts.sum()
    prediction_probability = source_probability.copy()
    for group, source_mass, target_mass in zip(groups, p, forecast):
        if source_mass > 0 and target_mass != source_mass:
            selection = state_groups == group
            prediction_probability[selection] *= target_mass / source_mass
    if not np.isclose(prediction_probability.sum(), 1) or np.any(prediction_probability <= 0):
        raise ValueError("Composition lost source support/probability mass")
    rows = []
    for i, group in enumerate(groups):
        reason = ("absent_latest" if new_counts[i] == 0 else "unmapped_fixed" if group.startswith("unmapped:")
                  else "insufficient_history_fixed" if not supported[i] else "shared_broad_trend")
        rows.append({"group": str(group), "previous_cells": int(old_counts[i]), "latest_cells": int(new_counts[i]),
                     "source_probability": float(p[i]), "prediction_probability": float(forecast[i]),
                     "supported": bool(supported[i]), "log_step_before_centering": float(step[i]), "reason": reason,
                     "effective_shared_cells_for_smoothing": effective_cells})
    return {"states": states.astype(str), "state_groups": state_groups, "source_counts": counts,
            "source_probability": source_probability, "prediction_probability": prediction_probability}, rows

def quotas(probabilities, n_cells, capacities):
    capacities = np.asarray(capacities)
    if capacities.shape != np.asarray(probabilities).shape or not np.issubdtype(capacities.dtype, np.integer) or np.any(capacities < 1):
        raise ValueError("Invalid source donor capacities")
    allocation = apportion(probabilities, n_cells)
    if np.any(allocation > capacities):
        raise ValueError("Requested quota exceeds distinct donor capacity; no replacement or fallback")
    return allocation

def coupled_donors(labels, states, allocations, seed):
    labels, states = np.asarray(labels), np.asarray(states)
    allocations = np.asarray(allocations)
    if (allocations.ndim != 2 or allocations.shape[1] != len(states)
            or not np.issubdtype(allocations.dtype, np.integer) or np.any(allocations < 1)
            or len(np.unique(allocations.sum(axis=1))) != 1 or len(np.unique(states)) != len(states)
            or set(labels) != set(states)):
        raise ValueError("Invalid coupled donor state/quotas")
    rng = np.random.default_rng(seed)
    chosen = [[] for _ in allocations]
    for index, state in enumerate(states):
        pool = rng.permutation(np.flatnonzero(labels == state))
        for arm, allocation in enumerate(allocations):
            if allocation[index] > len(pool):
                raise ValueError("Requested quota exceeds distinct donor capacity")
            chosen[arm].append(pool[:allocation[index]])
    order = rng.permutation(int(allocations[0].sum()))
    return [np.concatenate(pieces)[order] for pieces in chosen]

def mean_decomposition(previous, latest):
    """Exact mixture identity; unmatched groups remain an explicit remainder."""
    result = {}
    shared = sorted(set(previous["groups"]) & set(latest["groups"]))
    for space in ("log", "linear"):
        old, new = previous[f"{space}_mean"], latest[f"{space}_mean"]
        p = previous["counts"] / previous["counts"].sum()
        q = latest["counts"] / latest["counts"].sum()
        composition, within = np.zeros(old.shape[1]), np.zeros(old.shape[1])
        for group in shared:
            i = previous["groups"].tolist().index(group)
            j = latest["groups"].tolist().index(group)
            composition += (q[j] - p[i]) * old[i]
            within += q[j] * (new[j] - old[i])
        old_unmatched = ~np.isin(previous["groups"], shared)
        new_unmatched = ~np.isin(latest["groups"], shared)
        remainder = q[new_unmatched] @ new[new_unmatched] - p[old_unmatched] @ old[old_unmatched]
        delta = q @ new - p @ old
        np.testing.assert_allclose(composition + within + remainder, delta, rtol=1e-10, atol=1e-9)
        result.update({f"{space}_delta": delta, f"{space}_composition": composition,
                       f"{space}_within": within, f"{space}_unmatched": remainder})
    return result
