"""Numerical functions extracted unchanged; provenance is recorded in SOURCES.json."""
import numpy as np

def apportion(probabilities: np.ndarray, n_cells: int) -> np.ndarray:
    """Largest-remainder allocation with one donor for each supported state."""
    p = np.asarray(probabilities, dtype=np.float64)
    if not np.isfinite(p).all() or np.any(p <= 0) or not np.isclose(p.sum(), 1):
        raise ValueError("State probabilities must be positive and sum to one")
    if n_cells < len(p):
        raise ValueError("Too few output cells to retain every supported source state")
    ideal = p * n_cells
    counts = np.maximum(np.floor(ideal).astype(np.int64), 1)
    while counts.sum() < n_cells:
        # np.argmax provides a stable state-order tie break.
        counts[int(np.argmax(ideal - counts))] += 1
    while counts.sum() > n_cells:
        removable = np.where(counts > 1, counts - ideal, -np.inf)
        index = int(np.argmax(removable))
        if not np.isfinite(removable[index]):
            raise ValueError("Cannot satisfy state quota constraints")
        counts[index] -= 1
    return counts
