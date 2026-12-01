"""Whole-cell spatial assignment with fixed carriers, geometry and radius."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA

from ._vendor.geometry import center_coords, proper_rotation
from ._vendor.matching import neighbors, normalized_cost, assign_coordinates
from ._vendor.local_field import predict as local_field


def frame(a, b, fraction, minimum):
    ac, ar = center_coords(a.C)
    bc, br = center_coords(b.C)
    shared = [
        g
        for g in sorted(set(a.labels) & set(b.labels))
        if min(np.sum(a.labels == g), np.sum(b.labels == g)) >= minimum
    ]
    if len(shared) < 3:
        raise ValueError("Alignment requires three supported shared states; no identity fallback")
    ca = np.asarray([ac[a.labels == g].mean(0) for g in shared])
    cb = np.asarray([bc[b.labels == g].mean(0) for g in shared])
    if min(np.linalg.matrix_rank(ca), np.linalg.matrix_rank(cb)) < 2:
        raise ValueError("Shared centroids cannot identify rotation")
    rotation = proper_rotation(cb, ca, np.ones(len(shared)))
    radius = float(np.exp((1 - fraction) * np.log(ar) + fraction * np.log(br)))
    return [ac, bc @ rotation], radius, {"shared_states": shared, "rotation": rotation.tolist()}


def mixture(a, b, fraction, n, seed, minimum):
    if not 0 < fraction < 1:
        raise ValueError("Interpolation requires an interior target")
    positions, radius, meta = frame(a, b, fraction, minimum)
    rng = np.random.default_rng(seed)
    counts = [n - int(round(n * fraction)), int(round(n * fraction))]
    if any(count > len(pop.labels) for count, pop in zip(counts, [a, b])):
        raise ValueError("Mixture exceeds distinct donor capacity")
    rows = [rng.choice(len(pop.labels), count, replace=False) for count, pop in zip(counts, [a, b])]
    source = np.concatenate([np.full(len(r), s, dtype=int) for s, r in enumerate(rows)])
    row = np.concatenate(rows)
    x = np.concatenate([pop.dense(r) for pop, r in zip([a, b], rows)])
    slots = np.concatenate([p[r] for p, r in zip(positions, rows)])
    c = center_coords(slots)[0] * radius
    order = rng.permutation(n)
    return x[order], c[order], source[order], row[order], positions, meta


def raw_pca_features(a, b, dimension, fit_cells, seed):
    rng = np.random.default_rng(seed)
    count = min(fit_cells, len(a.labels), len(b.labels))
    if dimension >= min(2 * count, len(a.genes)):
        raise ValueError("PCA dimension exceeds available data")
    selected = [rng.choice(len(p.labels), count, replace=False) for p in [a, b]]
    model = PCA(n_components=dimension, svd_solver="randomized", random_state=seed)
    model.fit(np.concatenate([p.dense(r) for p, r in zip([a, b], selected)]).astype(float))
    return [model.transform(p.X.toarray().astype(float)) for p in [a, b]]


def match(coords, sources, rows, positions, features, fraction, k, field="mean"):
    slots = np.empty_like(coords, dtype=float)
    carriers = np.empty((len(coords), features[0].shape[1]), dtype=float)
    for s in (0, 1):
        mask = sources == s
        slots[mask] = positions[s][rows[mask]]
        carriers[mask] = features[s][rows[mask]]
    query = np.zeros_like(carriers)
    details = []
    for s, (position, z) in enumerate(zip(positions, features)):
        indices, info = neighbors(slots, position, np.where(sources == s, rows, -1), k=k)
        if field == "linear":
            q, extra = local_field(slots, position, z, indices, ridge=0.1, clip=True)
            info.update(extra)
        elif field == "mean":
            q = np.concatenate(
                [z[block].mean(1) for block in np.array_split(indices, max(1, len(indices) // 128))]
            )
        else:
            raise ValueError(f"Unknown local field: {field}")
        query += (1 - fraction if s == 0 else fraction) * q
        details.append(info)
    cost, scale = normalized_cost(query, carriers)
    row_ids, columns = linear_sum_assignment(cost)
    assignment = np.empty(len(coords), dtype=np.int64)
    assignment[row_ids] = columns
    result = assign_coordinates(coords, assignment)

    def sort(c):
        return c[np.lexsort((c[:, 2], c[:, 1], c[:, 0]))]

    if not np.array_equal(sort(result), sort(coords)):
        raise AssertionError("Spatial matching changed the coordinate multiset")
    return result, {
        "assignment": assignment.tolist(),
        "neighbors": details,
        "cost_scale": scale,
        "objective": float(cost[row_ids, columns].sum()),
        "coordinate_multiset_exact": True,
    }
