"""Numerical functions extracted unchanged; provenance is recorded in SOURCES.json."""
import numpy as np

def predict(queries, coordinates, features, indices, ridge, clip=True):
    result = np.empty((len(queries), features.shape[1]), dtype=float)
    maximum_condition = 0.
    clipped = 0
    for start in range(0, len(queries), 128):
        block = indices[start:start+128]
        offsets = coordinates[block]-queries[start:start+len(block), None, :]
        bandwidth = np.maximum(np.linalg.norm(offsets, axis=2).max(1), 1e-9)
        offsets = offsets/bandwidth[:, None, None]
        weights = np.exp(-.5*np.sum(offsets**2, axis=2))
        design = np.concatenate([np.ones((*offsets.shape[:2], 1)), offsets], axis=2)
        responses = features[block]
        normal = np.einsum('bki,bkj,bk->bij', design, design, weights)
        rhs = np.einsum('bki,bkj,bk->bij', design, responses, weights)
        penalty = ridge*weights.sum(1)
        for diagonal in (1, 2, 3):
            normal[:, diagonal, diagonal] += penalty
        condition = np.linalg.cond(normal)
        maximum_condition = max(maximum_condition, float(condition.max()))
        if not np.isfinite(condition).all() or (condition >= 1e8).any():
            raise RuntimeError('Local linear design failed conditioning guard')
        coefficients = np.linalg.solve(normal, rhs)
        query = coefficients[:, 0, :]
        if clip:
            bounded = np.clip(query, responses.min(1), responses.max(1))
            clipped += int(np.sum(query != bounded))
            query = bounded
        assert np.isfinite(query).all()
        result[start:start+len(block)] = query
    return result, {'neighbors': int(indices.shape[1]), 'ridge': ridge,
        'maximum_normal_condition': maximum_condition,
        'feature_clipping_fraction': clipped/result.size,
        'Gaussian_weights': True, 'intercept_unpenalized': True}
