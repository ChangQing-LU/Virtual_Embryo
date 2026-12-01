"""Source-only statistical readouts; unsupported states retain their observed values."""

import numpy as np

from ._vendor.expression import apply_gain, global_gain
from ._vendor.composition import (
    broad_labels,
    forecast_composition,
    quotas,
    coupled_donors,
    mean_decomposition,
)
from ._vendor.geometry import center_coords
from .data import export
from .models import fit_representations
from .spatial import mixture, match, raw_pca_features


def moments(pop, labels=None):
    from scipy import sparse

    labels = pop.labels if labels is None else labels
    groups, codes = np.unique(labels, return_inverse=True)
    counts = np.bincount(codes)
    log_sum = np.zeros((len(groups), len(pop.genes)))
    linear_sum = np.zeros_like(log_sum)
    for start in range(0, len(labels), 128):
        block = pop.X[start : start + 128].astype(float)
        index = codes[start : start + len(block.indptr) - 1]
        agg = sparse.csr_matrix(
            (np.ones(len(index)), (index, np.arange(len(index)))), shape=(len(groups), len(index))
        )
        log_sum += (agg @ block).toarray()
        block.data = np.expm1(block.data)
        linear_sum += (agg @ block).toarray()
    return {
        "groups": groups,
        "counts": counts,
        "log_mean": log_sum / counts[:, None],
        "linear_mean": linear_sum / counts[:, None],
    }


def global_mean(pop):
    total = np.zeros(len(pop.genes))
    for start in range(0, len(pop.labels), 128):
        block = pop.X[start : start + 128].astype(float)
        block.data = np.expm1(block.data)
        total += np.asarray(block.sum(0)).ravel()
    return total / len(pop.labels)


def uniform(pop, n, seed):
    if n > len(pop.labels):
        raise ValueError("Requested output exceeds distinct donor capacity")
    return np.random.default_rng(seed).choice(len(pop.labels), n, replace=False)


def save(run, config, name, seed, x, coords, populations, sources, rows, extra=None):
    sources = np.asarray(sources, dtype=int)
    source_ids = np.empty(len(x), dtype="U64")
    source_rows = np.empty(len(x), dtype=np.int64)
    for s, pop in enumerate(populations):
        mask = sources == s
        source_ids[mask] = pop.source_sha
        source_rows[mask] = pop.rows[rows[mask]]
    return export(
        run / "predictions" / f"{name}_seed{seed}.h5ad",
        x,
        coords,
        populations[0].genes,
        {
            "task": config["task"],
            "mode": config["mode"],
            "method": name,
            "seed": seed,
            "target_used": False,
            "external_data_used": False,
            **(extra or {}),
        },
        source_ids,
        source_rows,
    )


def t1(config, reader, run):
    a = reader.read("a", cap=config["source_cells"], seed=config["source_seed"])
    b = (
        reader.read("b", cap=config["source_cells"], seed=config["source_seed"] + 1)
        if "b" in config["inputs"]
        else a
    )
    n = config["output_cells"]
    result = []
    if config["mode"] == "forecast":
        elapsed = config["times"][1] - config["times"][0]
        horizon = config["times"][2] - config["times"][1]
        if horizon > config["composition"]["maximum_horizon_days"]:
            raise ValueError("Forecast horizon exceeds registered composition contract")
        arrays, composition_info = forecast_composition(
            a.labels, b.labels, config["composition"], elapsed_days=elapsed, horizon_days=horizon
        )
        counts = [
            quotas(arrays[k], n, arrays["source_counts"])
            for k in ["source_probability", "prediction_probability"]
        ]
        ma, mb = global_mean(a), global_mean(b)
        gain = global_gain(mb, mb - ma, config["strength"] * horizon / elapsed, config["gain_cap"])
        decomposition = mean_decomposition(
            moments(a, broad_labels(a.labels)), moments(b, broad_labels(b.labels))
        )
        within_gain = global_gain(
            mb, decomposition["linear_within"], config["strength"] * horizon / elapsed, config["gain_cap"]
        )
        from .artifacts import write_json

        write_json(run / "composition.json", composition_info)
        np.savez_compressed(
            run / "source_statistics.npz", gain=gain, within_gain=within_gain, **decomposition, **arrays
        )
    for seed in config["seeds"]:
        copy_rows = uniform(b, n, seed)
        donors = None
        if config["mode"] == "forecast":
            donors = coupled_donors(b.labels, arrays["states"], np.stack(counts), seed)
        for method in config["methods"]:
            ids = (
                copy_rows if method == "copy_uniform" else donors[1 if method in {"A01", "A11_within"} else 0]
            )
            x = b.dense(ids)
            if method in {"A10", "A11_within"}:
                x = apply_gain(x, gain if method == "A10" else within_gain)
            result.append(
                save(
                    run,
                    config,
                    method,
                    seed,
                    x,
                    None,
                    [b],
                    np.zeros(n, int),
                    ids,
                    {
                        "composition_enabled": method in {"A01", "A11_within"},
                        "expression_enabled": method in {"A10", "A11_within"},
                        "birth_enabled": False,
                    },
                )
            )
    return result


def t2(config, reader, run):
    a = reader.read("a", cap=config["source_cells"], seed=config["source_seed"])
    b = reader.read("b", cap=config["source_cells"], seed=config["source_seed"] + 1)
    populations = [a, b]
    t0, t1_, target = config["times"]
    fraction = (target - t0) / (t1_ - t0)
    learned_order = ["pca", "ae", "jepa", "jepa_block", "jepa_block_random"]
    learned = set(config["methods"]) & set(learned_order)
    features = {}
    if learned:
        representation_config = dict(
            config["representation"], methods=[m for m in learned_order if m in learned]
        )
        fitted = fit_representations(
            populations, representation_config, run / "models", config["training_seed"]
        )
        features = {method: [model.transform(p.X) for p in populations] for method, model in fitted.items()}
    if "raw_pca" in config["methods"] or "local_linear" in config["methods"]:
        features["raw_pca"] = raw_pca_features(
            a,
            b,
            config["representation"]["latent"],
            config["representation"]["fit_cells_per_source"],
            config["training_seed"],
        )
    result = []
    for seed in config["seeds"]:
        base_pop, base_index = (a, 0) if config["mode"] == "interp" else (b, 1)
        ids = uniform(base_pop, config["output_cells"], seed)
        result.append(
            save(
                run,
                config,
                "copy",
                seed,
                base_pop.dense(ids),
                base_pop.C[ids],
                populations,
                np.full(len(ids), base_index),
                ids,
            )
        )
        if config["mode"] == "interp":
            x, c, sources, rows, positions, meta = mixture(
                a, b, fraction, config["output_cells"], seed, config["minimum_cells"]
            )
            result.append(save(run, config, "mixture", seed, x, c, populations, sources, rows, meta))
            for method in config["methods"]:
                if method in {"copy", "mixture"}:
                    continue
                f = features["raw_pca" if method == "local_linear" else method]
                coords, info = match(
                    c,
                    sources,
                    rows,
                    positions,
                    f,
                    fraction,
                    config["neighbors"],
                    "linear" if method == "local_linear" else "mean",
                )
                result.append(
                    save(
                        run,
                        config,
                        method,
                        seed,
                        x,
                        coords,
                        populations,
                        sources,
                        rows,
                        {**info, "expression_exact_mixture": True},
                    )
                )
        else:
            h = (target - t1_) / (t1_ - t0)
            ar, br = center_coords(a.C)[1], center_coords(b.C)[1]
            radius = br * np.clip((br / ar) ** (config["radius_strength"] * h), 1, 2)
            c = center_coords(b.C[ids])[0] * radius
            x = b.dense(ids)
            if "radius" in config["methods"]:
                result.append(
                    save(run, config, "radius", seed, x, c, populations, np.ones(len(ids), int), ids)
                )
            if "supported_delta" in config["methods"]:
                ma, mb = moments(a), moments(b)
                groups = []
                for label in sorted(set(b.labels[ids])):
                    ai = np.flatnonzero(ma["groups"] == label)
                    bi = np.flatnonzero(mb["groups"] == label)
                    if not len(ai) or not len(bi):
                        continue
                    i, j = ai[0], bi[0]
                    if min(ma["counts"][i], mb["counts"][j]) < config["minimum_cells"]:
                        continue
                    mask = b.labels[ids] == label
                    gain = global_gain(
                        mb["linear_mean"][j],
                        mb["linear_mean"][j] - ma["linear_mean"][i],
                        config["strength"] * h,
                        config["gain_cap"],
                    )
                    x[mask] = apply_gain(x[mask], gain)
                    groups.append(str(label))
                result.append(
                    save(
                        run,
                        config,
                        "supported_delta",
                        seed,
                        x,
                        c,
                        populations,
                        np.ones(len(ids), int),
                        ids,
                        {
                            "supported_groups": groups,
                            "radius": radius,
                            "recipe": "O037-family; newly sampled candidate, no inherited official score",
                        },
                    )
                )
    return result


def t3(config, reader, run):
    from .artifacts import write_json
    from .perturbation import state_coverage, effect_diagnostics

    wt = reader.read("train_wt", cap=config["source_cells"], seed=config["source_seed"])
    ko = reader.read("train_ko", cap=config["source_cells"], seed=config["source_seed"] + 1)
    query = reader.read("query_wt", cap=config["source_cells"], seed=config["source_seed"] + 2)
    mw, mk = moments(wt), moments(ko)
    result = []
    for seed in config["seeds"]:
        ids = uniform(query, config["output_cells"], seed)
        x = query.dense(ids)
        coverage = state_coverage(wt.labels, ko.labels, query.labels[ids], config["minimum_cells"])
        write_json(run / f"t3_support_seed{seed}.json", coverage)
        if "state_shift" in config["methods"] and not coverage["supported_cells"]:
            raise ValueError(
                "T3 state_shift has zero supported query cells; inspect the state coverage report"
            )
        for method in config["methods"]:
            y = x.copy()
            supported = []
            if method == "state_shift":
                for label in sorted(set(query.labels[ids])):
                    wi, ki = np.flatnonzero(mw["groups"] == label), np.flatnonzero(mk["groups"] == label)
                    if not len(wi) or not len(ki):
                        continue
                    i, j = wi[0], ki[0]
                    if min(mw["counts"][i], mk["counts"][j]) < config["minimum_cells"]:
                        continue
                    mask = query.labels[ids] == label
                    delta = np.clip(
                        config["strength"] * (mk["log_mean"][j] - mw["log_mean"][i]),
                        -config["max_log_shift"],
                        config["max_log_shift"],
                    )
                    linear = np.expm1(np.maximum(x[mask].astype(float) + delta, 0))
                    totals = linear.sum(1)
                    if np.any(totals <= 0):
                        raise ValueError("T3 additive response collapsed a row")
                    linear *= (np.expm1(x[mask].astype(float)).sum(1) / totals)[:, None]
                    y[mask] = np.log1p(linear).astype(np.float32)
                    supported.append(str(label))
            effect = effect_diagnostics(x, y)
            if method == "state_shift" and effect["changed_values"] == 0:
                raise ValueError("T3 state_shift produced exactly WT identity; no effective perturbation")
            result.append(
                save(
                    run,
                    config,
                    method,
                    seed,
                    y,
                    query.C[ids],
                    [query],
                    np.zeros(len(ids), int),
                    ids,
                    {
                        "supported_groups": supported,
                        "state_coverage": coverage,
                        "effect": effect,
                        "scope": "Same-KO cell holdout diagnostic"
                        if config["mode"] == "cell_holdout"
                        else "Cross-gene transfer hypothesis; not learned unseen-KO response",
                        "baseline_implementation": "local bounded state mean-shift; not official shift_transfer reproduction",
                    },
                )
            )
    return result
