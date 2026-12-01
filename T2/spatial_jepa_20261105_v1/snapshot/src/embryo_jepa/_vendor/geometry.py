"""Numerical functions extracted unchanged; provenance is recorded in SOURCES.json."""
import numpy as np

def center_coords(coords):
    c = coords - coords.mean(0)
    radius = float(np.sqrt(np.mean(np.sum(c*c, axis=1))))
    if radius <= 0:
        raise ValueError('Degenerate coordinates')
    return c / radius, radius

def proper_rotation(source, target, weights):
    cross = (source * weights[:, None]).T @ target
    u, _, vt = np.linalg.svd(cross)
    d = np.eye(3)
    d[-1, -1] = np.linalg.det(u @ vt)
    return u @ d @ vt
