"""Source-only P3 temporal readouts with paired expression and geometry controls.

State names are compared literally. Unsupported states keep their donor expression
and, for the state geometry candidate, their donor coordinates. A spatial matching
candidate permutes coordinate slots; a geometry candidate changes the slots.
"""

from pathlib import Path
import re

import numpy as np

from .artifacts import write_json
from .baselines import moments, save, uniform
from .spatial import frame, match, mixture, raw_pca_features
from . import t2_encoding
from ._vendor.geometry import center_coords


def _number(options, key, default, lower=0, upper=None):
    value = float(options.get(key, default))
    if not np.isfinite(value) or value < lower or (upper is not None and value > upper):
        raise ValueError(f"Invalid {key}: {value}")
    return value


def damped_horizon(horizon, decay_days):
    """Integrated exponentially decaying velocity; never exceeds elapsed time."""
    if horizon < 0 or not np.isfinite(horizon) or decay_days <= 0 or not np.isfinite(decay_days):
        raise ValueError("Forecast horizon must be nonnegative and decay_days positive")
    return float(-decay_days * np.expm1(-horizon / decay_days))


def temporal_slope(times, values, half_life_days=1.0):
    """Recency-weighted least-squares slope, allowing irregular stage spacing."""
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    if len(times) < 2 or np.any(np.diff(times) <= 0) or values.shape[0] != len(times):
        raise ValueError("Trend requires at least two ordered stages")
    if half_life_days <= 0 or not np.isfinite(half_life_days):
        raise ValueError("trend_half_life_days must be positive")
    weights = np.exp2((times - times[-1]) / half_life_days)
    centered = times - np.average(times, weights=weights)
    coefficients = weights * centered / np.sum(weights * centered**2)
    return np.tensordot(coefficients, values, axes=(0, 0))


def bounded_shift(x, delta, max_log_shift):
    """Add a bounded log-space shift and restore each donor's linear library.

    The bound applies before library restoration. The diagnostic records the
    actual final change as normalization can alter that bound.
    """
    if not np.isfinite(max_log_shift) or max_log_shift < 0:
        raise ValueError("max_log_shift must be finite and nonnegative")
    source = np.asarray(x, dtype=float)
    shift = np.clip(np.asarray(delta, dtype=float), -max_log_shift, max_log_shift)
    if not np.isfinite(source).all() or not np.isfinite(shift).all() or np.any(source < 0):
        raise ValueError("Nonfinite or negative expression")
    if not np.any(shift):
        return np.asarray(x, dtype=np.float32).copy()
    original = np.expm1(source).sum(1)
    linear = np.expm1(np.maximum(source + shift, 0))
    totals = linear.sum(1)
    # An all-negative update may collapse a very sparse donor. Retain that donor.
    good = (totals > 0) & (original > 0)
    result = source.copy()
    linear[good] *= (original[good] / totals[good])[:, None]
    result[good] = np.log1p(linear[good])
    return result.astype(np.float32)


def _table(stat):
    return {str(label): i for i, label in enumerate(stat["groups"])}


def _trend_indices(variant, count):
    window = variant.get("trend_stages", count)
    if not isinstance(window, int) or isinstance(window, bool) or window < 2:
        raise ValueError("trend_stages must be an integer of at least two")
    return np.arange(max(0, count - window), count)


def _expression(x, labels, sources, statistics, times, target, variant, mode, minimum):
    y = x.copy()
    tables = [_table(stat) for stat in statistics]
    strength = _number(variant, "strength", 0.5, upper=1)
    cap = _number(variant, "max_log_shift", 0.25)
    half_life = _number(variant, "trend_half_life_days", 1.0, lower=np.finfo(float).eps)
    eligible = set(_trend_indices(variant, len(times))) if mode == "extrap" else {0, 1}
    supported, state_details = [], []
    for label in sorted(set(labels)):
        indices = [
            s for s, (table, stat) in enumerate(zip(tables, statistics))
            if s in eligible and label in table and stat["counts"][table[label]] >= minimum
        ]
        required = len(indices) == 2 if mode == "interp" else len(indices) >= 2 and len(times) - 1 in indices
        detail = {"state": str(label), "supported_stages": indices, "supported": bool(required)}
        state_details.append(detail)
        if not required:
            continue
        supported.append(str(label))
        means = np.asarray([statistics[s]["log_mean"][tables[s][label]] for s in indices])
        if mode == "interp":
            fraction = (target - times[0]) / (times[1] - times[0])
            desired = (1 - fraction) * means[0] + fraction * means[1]
            for source in (0, 1):
                mask = (labels == label) & (sources == source)
                if mask.any():
                    y[mask] = bounded_shift(x[mask], strength * (desired - means[source]), cap)
        else:
            horizon = damped_horizon(
                target - times[-1], _number(variant, "decay_days", 1.0, lower=np.finfo(float).eps)
            )
            slope = temporal_slope(np.asarray(times)[indices], means, half_life)
            mask = labels == label
            y[mask] = bounded_shift(x[mask], strength * horizon * slope, cap)
            detail.update(effective_horizon_days=horizon, slope_rms=float(np.sqrt(np.mean(slope**2))))
    old_library = np.expm1(x.astype(float)).sum(1)
    new_library = np.expm1(y.astype(float)).sum(1)
    return y, {
        "supported_states": supported,
        "states": state_details,
        "supported_fraction": float(np.mean(np.isin(labels, supported))),
        "changed_cells": int(np.any(y != x, axis=1).sum()),
        "max_actual_log_shift": float(np.max(np.abs(y - x))),
        "max_library_relative_error": float(np.max(np.abs(new_library - old_library) / old_library)),
        "pre_normalization_log_shift_cap": cap,
        "library_preserved": True,
        "state_names": "literal; no automatic cross-stage label harmonization",
    }


def _state_geometry(coords, sources, rows, populations, positions, fraction, minimum, variant):
    """Move each supported donor by its state centroid's interpolated displacement."""
    strength = _number(variant, "geometry_strength", 0.5, upper=1)
    cap = _number(variant, "max_displacement", 0.15)
    slots = np.empty_like(coords)
    labels = np.empty(len(rows), dtype=object)
    for source, pop in enumerate(populations):
        mask = sources == source
        slots[mask] = positions[source][rows[mask]]
        labels[mask] = pop.labels[rows[mask]]
    # mixture() applies one affine normalization to all selected normalized slots.
    scale = center_coords(coords)[1] / center_coords(slots)[1]
    result = coords.copy()
    supported = []
    for label in sorted(set(labels)):
        masks = [pop.labels == label for pop in populations]
        if min(int(mask.sum()) for mask in masks) < minimum:
            continue
        supported.append(str(label))
        centroids = [position[mask].mean(0) for position, mask in zip(positions, masks)]
        target = (1 - fraction) * centroids[0] + fraction * centroids[1]
        for source in (0, 1):
            displacement = strength * (target - centroids[source])
            norm = np.linalg.norm(displacement)
            if norm > cap:
                displacement *= cap / norm
            result[(labels == label) & (sources == source)] += displacement * scale
    displacement = np.linalg.norm(result - coords, axis=1)
    return result, {
        "supported_states": supported,
        "supported_fraction": float(np.mean(np.isin(labels, supported))),
        "coordinate_multiset_exact": bool(np.array_equal(result, coords)),
        "changed_coordinate_cells": int((displacement > 0).sum()),
        "max_displacement_physical": float(displacement.max()),
        "max_displacement_normalized": cap,
        "geometry_operation": "bounded state centroid deformation; not coordinate reassignment",
    }


def _radius(coords, radii, times, target, variant):
    half_life = _number(variant, "trend_half_life_days", 1.0, lower=np.finfo(float).eps)
    strength = _number(variant, "radius_strength", 0.5, upper=1)
    horizon = damped_horizon(
        target - times[-1], _number(variant, "decay_days", 1.0, lower=np.finfo(float).eps)
    )
    lower = _number(variant, "min_radius_ratio", 0.8, lower=np.finfo(float).eps, upper=1)
    upper = _number(variant, "max_radius_ratio", 1.6, lower=1)
    selected = _trend_indices(variant, len(times))
    slope = float(temporal_slope(np.asarray(times)[selected], np.log(radii[selected]), half_life))
    ratio = float(np.exp(np.clip(strength * horizon * slope, np.log(lower), np.log(upper))))
    center = coords.mean(0)
    return center + (coords - center) * ratio, {
        "radius_ratio": ratio,
        "log_radius_slope_per_day": slope,
        "effective_horizon_days": horizon,
        "radius_source_indices": selected.tolist(),
        "coordinate_multiset_exact": bool(ratio == 1),
        "geometry_operation": "isotropic scaling of the same late-stage donors about their centroid",
    }


def generate(config, reader, run):
    """Generate registered T2 candidates using only explicit history source roles."""
    run = Path(run)
    roles = list(config["history_roles"])
    times = np.asarray(config["times"], dtype=float)
    target = float(config["target_time"])
    mode = config["mode"]
    if config["task"] != "T2" or mode not in {"interp", "extrap"}:
        raise ValueError("release_t2 requires task T2 and mode interp/extrap")
    if len(roles) < 2 or len(set(roles)) != len(roles) or "target" in roles:
        raise ValueError("At least two distinct history roles excluding target are required")
    if len(times) != len(roles) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("times must match history_roles in strictly increasing order")
    if not np.isfinite(target) or target in times:
        raise ValueError("Target must be finite and absent from the history")
    if (mode == "interp" and not times[0] < target < times[-1]) or (mode == "extrap" and target <= times[-1]):
        raise ValueError("Target time disagrees with interpolation/extrapolation mode")
    minimum = int(config.get("minimum_cells", 30))
    if minimum < 1:
        raise ValueError("minimum_cells must be positive")
    variants = config["variants"]
    allowed = {"copy", "mixture", "raw_pca", "state_expression", "state_geometry", "representation_match"} if mode == "interp" else {
        "copy", "radius_trend", "state_expression", "state_expression_radius", "representation_match"
    }
    names = [variant["name"] for variant in variants]
    if not names or len(set(names)) != len(names) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", n) for n in names):
        raise ValueError("Variant names must be unique safe file names")
    if any(variant["kind"] not in allowed for variant in variants):
        raise ValueError("Unsupported T2 variant for this mode")
    t2_encoding.validate(config)
    populations = [
        reader.read(role, cap=config.get("source_cells"), seed=config["source_seed"] + index)
        for index, role in enumerate(roles)
    ]
    if any(pop.C is None or pop.C.shape != (len(pop.labels), 3) for pop in populations):
        raise ValueError("All T2 history sources require 3D coordinates")
    if any(pop.genes != populations[0].genes for pop in populations):
        raise ValueError("History gene panels/order differ")
    statistics = [moments(pop) for pop in populations]
    radii = np.asarray([center_coords(pop.C)[1] for pop in populations])
    model_dir = run / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    stats_path = model_dir / "release_t2_source_statistics.npz"
    arrays = {"times": times, "radii": radii}
    for index, stat in enumerate(statistics):
        arrays.update({f"s{index}_{key}": np.asarray(value, dtype=str) if key == "groups" else value
                       for key, value in stat.items()})
    # Use exclusive creation so repeated generation cannot overwrite fitted statistics.
    with stats_path.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    source_report = {
        "history_roles": roles, "times": times, "target_time": target,
        "source_cells": [len(pop.labels) for pop in populations],
        "source_sha256": [pop.source_sha for pop in populations],
        "radii": radii, "target_used": False,
        "state_policy": "Literal labels; insufficient states retain observed donor values",
    }
    if mode == "interp":
        right = int(np.searchsorted(times, target))
        pair = [right - 1, right]
        pair_populations = [populations[index] for index in pair]
        pair_statistics = [statistics[index] for index in pair]
        pair_times = times[pair]
        fraction = float((target - pair_times[0]) / (pair_times[1] - pair_times[0]))
        source_report.update(interpolation_roles=[roles[index] for index in pair], fraction=fraction)
        features = None
        if any(variant["kind"] == "raw_pca" for variant in variants):
            representation = config.get("representation", {})
            features = raw_pca_features(
                *pair_populations, representation.get("latent", 32),
                representation.get("fit_cells_per_source", 1024), config.get("training_seed", 11)
            )
            with (model_dir / "release_t2_raw_pca_features.npz").open("xb") as handle:
                np.savez_compressed(handle, first=features[0], second=features[1])
    else:
        pair = [len(populations) - 2, len(populations) - 1]
        pair_populations = [populations[index] for index in pair]
        pair_times = times[pair]
    encoded_features, encoded_metadata = {}, {}
    if any(v["kind"] == "representation_match" for v in variants):
        encoded_features, encoded_metadata = t2_encoding.fit(
            pair_populations, config, model_dir / "t2_representations"
        )
        source_report["representation_roles"] = [roles[index] for index in pair]
        if mode == "extrap":
            extrap_positions, _, extrap_alignment = frame(*pair_populations, 1.0, minimum)
    write_json(model_dir / "release_t2_diagnostics.json", source_report)
    results = []
    for seed in config["seeds"]:
        if mode == "interp":
            base = pair_populations[0]
            copy_rows = uniform(base, config["output_cells"], seed)
            mix = None
            if any(variant["kind"] != "copy" for variant in variants):
                mix = mixture(*pair_populations, fraction, config["output_cells"], seed, minimum)
        else:
            base = populations[-1]
            copy_rows = uniform(base, config["output_cells"], seed)
        for variant in variants:
            kind = variant["kind"]
            extra = {"variant": variant, "history_roles": roles, "target_time": target,
                     "expression_enabled": False, "geometry_enabled": False,
                     "coordinate_assignment_enabled": False}
            if mode == "interp" and kind != "copy":
                x, c, sources, rows, positions, meta = mix
                extra.update(meta, paired_control="mixture")
                donors = pair_populations
                labels = np.asarray([donors[s].labels[r] for s, r in zip(sources, rows)])
                if kind == "raw_pca":
                    c, info = match(c, sources, rows, positions, features, fraction, config.get("neighbors", 15))
                    extra.update(info, coordinate_assignment_enabled=True, expression_exact_mixture=True)
                elif kind == "representation_match":
                    encoder = variant["encoder"]
                    c, info = match(c, sources, rows, positions, encoded_features[encoder], fraction,
                                    config.get("neighbors", 15), field=variant.get("field", "mean"))
                    extra.update(info, coordinate_assignment_enabled=True, expression_exact_mixture=True,
                                 representation=encoded_metadata[encoder])
                elif kind == "state_expression":
                    x, info = _expression(x, labels, sources, pair_statistics, pair_times, target,
                                          variant, mode, minimum)
                    extra.update(info, expression_enabled=True, coordinates_exact_mixture=True)
                elif kind == "state_geometry":
                    c, info = _state_geometry(c, sources, rows, donors, positions, fraction, minimum, variant)
                    extra.update(info, geometry_enabled=True, expression_exact_mixture=True)
            else:
                x, c = base.dense(copy_rows), base.C[copy_rows].copy()
                sources, rows, donors = np.zeros(len(copy_rows), int), copy_rows, [base]
                if mode == "extrap":
                    extra["paired_control"] = "copy"
                    if kind in {"state_expression", "state_expression_radius"}:
                        x, info = _expression(x, base.labels[copy_rows], sources, statistics, times,
                                              target, variant, mode, minimum)
                        extra.update(info, expression_enabled=True)
                    if kind in {"radius_trend", "state_expression_radius", "representation_match"}:
                        c, info = _radius(c, radii, times, target, variant)
                        extra.update(info, geometry_enabled=True)
                    if kind == "representation_match":
                        encoder = variant["encoder"]
                        horizon = damped_horizon(
                            target - times[-1], _number(variant, "decay_days", 1.0,
                                                       lower=np.finfo(float).eps)
                        )
                        strength = _number(variant, "latent_trend_strength", 0.5, upper=1)
                        extrap_fraction = 1 + strength * horizon / (pair_times[1] - pair_times[0])
                        c, info = match(c, np.ones(len(rows), int), rows, extrap_positions,
                                        encoded_features[encoder], extrap_fraction,
                                        config.get("neighbors", 15), field=variant.get("field", "mean"))
                        extra.update(info, coordinate_assignment_enabled=True, expression_exact_copy=True,
                                     representation=encoded_metadata[encoder], paired_control="radius_trend",
                                     latent_query_fraction=extrap_fraction, alignment=extrap_alignment,
                                     temporal_scope="damped local latent field; no learned time dynamics")
            results.append(save(run, config, variant["name"], seed, x, c, donors, sources, rows, extra))
    return results
