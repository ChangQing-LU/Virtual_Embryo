"""Multi-stage T1 trends with fixed late-stage donors and bounded readouts.

Only ``history_roles`` are read. A released stage can be a historical source in
one run and a held-out target in another; the caller freezes that distinction.
These are population trends, not inferred single-cell developmental paths.
"""

from pathlib import Path
import re

import numpy as np

from .artifacts import write_json
from .baselines import global_mean, moments, save
from ._vendor.composition import broad_labels
from ._vendor.allocation import apportion
from ._vendor.expression import apply_gain, global_gain


def damped_horizon(horizon, decay):
    """Effective days; the per-day extrapolation weight decreases with horizon."""
    if not np.isfinite([horizon, decay]).all() or horizon <= 0 or decay < 0:
        raise ValueError("Positive forecast horizon and nonnegative decay required")
    return float(horizon / (1 + decay * horizon))


def weighted_slope(times, means, weights):
    """Fit a linear population trend; generation uses equal weights per stage."""
    times = np.asarray(times, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if (
        times.ndim != 1
        or len(times) < 2
        or means.ndim != 2
        or means.shape[0] != len(times)
        or weights.shape != times.shape
        or not np.isfinite(times).all()
        or not np.isfinite(means).all()
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Ordered times, finite means and positive trend weights required")
    weights = weights / weights.sum()
    centered = times - weights @ times
    denominator = weights @ np.square(centered)
    centered_means = means - weights @ means
    return (weights * centered) @ centered_means / denominator


def additive_readout(expression, delta, maximum):
    """Bound final log changes and preserve each donor's linear library total.

After the log-additive update and library restoration, a common linear mixing
coefficient per cell brings every gene inside its original log-space bounds.
Both ends of that mixture have the same library total. Source zeroes may become
positive; zero updates are exact identity. Processing blocks limits RNA memory.
"""
    x = np.asarray(expression, dtype=np.float32)
    delta = np.asarray(delta, dtype=np.float64)
    if (
        x.ndim != 2
        or delta.shape != (x.shape[1],)
        or not np.isfinite(x).all()
        or np.any(x < 0)
        or not np.isfinite(delta).all()
        or not np.isfinite(maximum)
        or maximum < 0
    ):
        raise ValueError("Invalid additive expression, displacement or change bound")
    if maximum == 0 or not np.any(delta):
        return x.copy()
    delta = np.clip(delta, -maximum, maximum)
    result = x.copy()
    for start in range(0, len(x), 128):
        block = x[start : start + 128].astype(np.float64)
        original = np.expm1(block)
        total = original.sum(axis=1)
        if not np.isfinite(total).all() or np.any(total <= 0):
            raise ValueError("Invalid donor library for additive readout")
        shifted = np.expm1(np.maximum(block + delta, 0))
        changed_total = shifted.sum(axis=1)
        if not np.isfinite(changed_total).all() or np.any(changed_total <= 0):
            raise ValueError("Additive update collapsed a donor library")
        shifted *= (total / changed_total)[:, None]
        change = shifted - original
        bound = np.where(
            change > 0,
            np.expm1(block + maximum) - original,
            np.expm1(np.maximum(block - maximum, 0)) - original,
        )
        ratios = np.divide(bound, change, out=np.ones_like(change), where=change != 0)
        mixing = np.clip(ratios.min(axis=1), 0, 1)
        adjusted = original + mixing[:, None] * change
        result[start : start + len(block)] = np.log1p(np.maximum(adjusted, 0)).astype(np.float32)
    return result


def _variants(config):
    variants = config["variants"]
    if not variants or len({v["name"] for v in variants}) != len(variants):
        raise ValueError("Nonempty variants with unique names required")
    normalized = []
    for variant in variants:
        kind = variant["kind"]
        common = {"name", "kind", "donor_selection"}
        allowed = {
            "copy": common,
            "global_multiplicative": common | {"strength", "gain_cap", "horizon_decay"},
            "state_additive": common | {
                "strength", "max_log_shift", "minimum_cells", "minimum_timepoints",
                "shrinkage_cells", "horizon_decay", "label_level",
            },
        }
        if kind not in allowed or set(variant) - allowed[kind]:
            raise ValueError(f"Unknown T1 variant or parameters: {variant}")
        if not isinstance(variant["name"], str) or not re.fullmatch(r"[A-Za-z0-9_-]+", variant["name"]):
            raise ValueError("Variant names must be safe filename identifiers")
        values = dict(variant)
        values.setdefault("donor_selection", "uniform")
        if values["donor_selection"] not in {"uniform", "state_quota"}:
            raise ValueError("Unknown donor selection")
        if kind != "copy":
            values.setdefault("strength", 0.25)
            values.setdefault("horizon_decay", 0.5)
            for key in ("strength", "horizon_decay"):
                if not np.isfinite(values[key]) or values[key] < 0:
                    raise ValueError(f"Nonnegative finite {key} required")
        if kind == "global_multiplicative":
            values.setdefault("gain_cap", 3.0)
            if not np.isfinite(values["gain_cap"]) or values["gain_cap"] < 1:
                raise ValueError("Global gain cap must be at least one")
        if kind == "state_additive":
            for key, default in {
                "max_log_shift": 0.1, "minimum_cells": 30, "minimum_timepoints": 2,
                "shrinkage_cells": 30.0, "label_level": "exact",
            }.items():
                values.setdefault(key, default)
            if values["label_level"] not in {"exact", "broad"}:
                raise ValueError("State labels must use exact identities or the existing broad map")
            for key in ("minimum_cells", "minimum_timepoints"):
                minimum = 2 if key == "minimum_timepoints" else 1
                if type(values[key]) is not int or values[key] < minimum:
                    raise ValueError(f"Invalid integer {key}")
            for key in ("max_log_shift", "shrinkage_cells"):
                if not np.isfinite(values[key]) or values[key] < 0:
                    raise ValueError(f"Nonnegative finite {key} required")
        normalized.append(values)
    return normalized


def select_donors(labels, n, seed, strategy):
    """Select distinct latest-stage rows; state_quota changes only donor selection."""
    labels = np.asarray(labels)
    if n > len(labels) or strategy not in {"uniform", "state_quota"}:
        raise ValueError("Invalid donor selection or capacity")
    rng = np.random.default_rng(seed)
    base = rng.choice(len(labels), n, replace=False)
    if strategy == "uniform":
        return base
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    allocation = apportion(counts / counts.sum(), n)
    if np.any(allocation > counts):
        raise ValueError("State quota exceeds distinct donor capacity")
    current = np.bincount(inverse[base], minlength=len(counts))
    remove = []
    for i, excess in enumerate(current - allocation):
        if excess > 0:
            remove.extend(np.flatnonzero(inverse[base] == i)[-excess:])
    selected = np.zeros(len(labels), dtype=bool)
    selected[base] = True
    additions = []
    for i, deficit in enumerate(allocation - current):
        if deficit > 0:
            pool = np.flatnonzero((inverse == i) & ~selected)
            additions.extend(rng.choice(pool, deficit, replace=False))
    result = base.copy()
    result[np.asarray(remove, dtype=int)] = additions
    return result


def _state_statistics(populations, level):
    labels = [broad_labels(p.labels) if level == "broad" else p.labels for p in populations]
    summaries = [moments(p, lab) for p, lab in zip(populations, labels)]
    states = np.unique(labels[-1]).astype(str)
    counts = np.zeros((len(populations), len(states)), dtype=np.int64)
    means = np.zeros((len(populations), len(states), len(populations[-1].genes)), dtype=np.float64)
    for source, summary in enumerate(summaries):
        lookup = {str(state): i for i, state in enumerate(summary["groups"])}
        for index, state in enumerate(states):
            if state in lookup:
                row = lookup[state]
                counts[source, index] = summary["counts"][row]
                means[source, index] = summary["log_mean"][row]
    return labels[-1], states, counts, means


def generate(config, reader, run):
    """Generate fixed-donor forecasts from an explicitly ordered source history."""
    run = Path(run)
    roles = config["history_roles"]
    times = np.asarray(config["times"], dtype=np.float64)
    target = config["target_time"]
    if (
        config["task"] != "T1"
        or config["mode"] != "forecast"
        or len(roles) < 2
        or len(set(roles)) != len(roles)
        or "target" in roles
        or times.shape != (len(roles),)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or not np.isfinite(target)
        or target <= times[-1]
    ):
        raise ValueError("T1 needs distinct historical roles, ordered times and a later target")
    variants = _variants(config)
    populations = [
        reader.read(role, cap=config["source_cells"], seed=config["source_seed"] + i)
        for i, role in enumerate(roles)
    ]
    latest = populations[-1]
    if any(p.genes != latest.genes for p in populations):
        raise ValueError("Historical populations must share the exact ordered panel")
    horizon = float(target - times[-1])
    arrays = {"times": times}
    state_cache = {}
    plans = []
    if any(v["kind"] == "global_multiplicative" for v in variants):
        means = np.asarray([global_mean(p) for p in populations])
        weights = np.asarray([len(p.labels) for p in populations])
        slope = weighted_slope(times, means, np.ones(len(times)))
        arrays.update(global_linear_means=means, global_slope=slope, global_counts=weights)
    for variant in variants:
        kind, name = variant["kind"], variant["name"]
        plan = {"parameters": variant, "kind": kind, "name": name}
        if kind != "copy":
            effective = damped_horizon(horizon, variant["horizon_decay"])
            plan["effective_horizon_days"] = effective
        if kind == "global_multiplicative":
            gain = global_gain(means[-1], slope, variant["strength"] * effective, variant["gain_cap"])
            arrays[f"{name}__gain"] = gain
            plan["gain"] = gain
        elif kind == "state_additive":
            level = variant["label_level"]
            if level not in state_cache:
                state_cache[level] = _state_statistics(populations, level)
                _, states, counts, log_means = state_cache[level]
                arrays.update({
                    f"{level}__states": states,
                    f"{level}__counts": counts,
                    f"{level}__log_means": log_means,
                })
            labels, states, counts, log_means = state_cache[level]
            shifts = np.zeros((len(states), len(latest.genes)), dtype=np.float64)
            support = []
            for index, state in enumerate(states):
                valid = counts[:, index] >= variant["minimum_cells"]
                supported = bool(valid[-1] and valid.sum() >= variant["minimum_timepoints"])
                shrinkage = 0.0
                if supported:
                    state_counts = counts[valid, index]
                    shrinkage = float(state_counts.min() / (state_counts.min() + variant["shrinkage_cells"]))
                    state_slope = weighted_slope(times[valid], log_means[valid, index], np.ones(valid.sum()))
                    shifts[index] = np.clip(
                        variant["strength"] * effective * shrinkage * state_slope,
                        -variant["max_log_shift"], variant["max_log_shift"],
                    )
                support.append({
                    "state": str(state), "counts": counts[:, index].tolist(),
                    "supported": supported, "fit_times": times[valid].tolist() if supported else [],
                    "shrinkage": shrinkage,
                    "reason": "supported_trend" if supported else "insufficient_history_identity",
                })
            arrays[f"{name}__log_shifts"] = shifts
            plan.update(labels=labels, states=states, shifts=shifts, support=support)
        plans.append(plan)
    report = {
        "schema": 1, "target_time": float(target), "horizon_days": horizon,
        "target_used": False, "trend": "equal-stage-weight regression of stage-level means",
        "count_usage": "state support thresholds and shrinkage only; not temporal regression weights",
        "horizon_rule": "h / (1 + horizon_decay * h); per-day trend is attenuated",
        "donors": "distinct latest-stage rows; variants sharing selection and seed use identical rows",
        "library": "each output preserves its donor expm1 expression sum",
        "history": [
            {"role": role, "time": float(time), "sha256": pop.source_sha, "cells": len(pop.labels)}
            for role, time, pop in zip(roles, times, populations)
        ],
        "variants": [
            {key: value for key, value in p.items() if key not in {"gain", "labels", "states", "shifts"}}
            for p in plans
        ],
    }
    run.mkdir(parents=True, exist_ok=True)
    write_json(run / "t1_release_fit.json", report)
    np.savez_compressed(run / "t1_release_statistics.npz", **arrays)
    records = []
    for seed in config["seeds"]:
        donor_cache = {}
        for plan in plans:
            strategy = plan["parameters"]["donor_selection"]
            if strategy not in donor_cache:
                donor_cache[strategy] = select_donors(
                    latest.labels, config["output_cells"], seed, strategy
                )
            ids = donor_cache[strategy]
            x = latest.dense(ids)
            y = x.copy()
            supported_cells = 0
            if plan["kind"] == "global_multiplicative":
                for start in range(0, len(x), 128):
                    y[start : start + 128] = apply_gain(x[start : start + 128], plan["gain"])
                supported_cells = len(x)
            elif plan["kind"] == "state_additive":
                for index, state in enumerate(plan["states"]):
                    mask = plan["labels"][ids] == state
                    if plan["support"][index]["supported"]:
                        supported_cells += int(mask.sum())
                        y[mask] = additive_readout(
                            x[mask], plan["shifts"][index], plan["parameters"]["max_log_shift"]
                        )
            changed = np.any(y != x, axis=1)
            records.append(save(
                run, config, plan["name"], seed, y, None, [latest], np.zeros(len(ids), int), ids,
                {
                    "variant": plan["parameters"], "history_roles": list(roles),
                    "history_times": times.tolist(), "target_time": float(target),
                    "horizon_days": horizon, "effective_horizon_days": plan.get("effective_horizon_days", 0),
                    "supported_cells": supported_cells, "supported_fraction": supported_cells / len(x),
                    "changed_cells": int(changed.sum()), "changed_fraction": float(changed.mean()),
                    "maximum_absolute_log_change": float(np.max(np.abs(y - x))),
                    "donor_selection": strategy,
                    "fixed_latest_donors": True, "birth_enabled": False,
                },
            ))
    return records
