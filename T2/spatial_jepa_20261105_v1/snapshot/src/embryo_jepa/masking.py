"""Training-only coexpression blocks and a size-matched random-block control.

This tests structured masking, not a reproduction of BioM-JEPA's block targets.
"""

import numpy as np
from sklearn.cluster import FeatureAgglomeration
import torch


def gene_blocks(training_sources, seed):
    # Remove source means so endpoint differences alone do not define blocks.
    centered = np.concatenate([x - x.mean(0) for x in training_sources]).astype(float)
    centered /= np.maximum(np.linalg.norm(centered, axis=0), 1e-8)
    groups = (
        FeatureAgglomeration(n_clusters=min(16, centered.shape[1]), linkage="ward")
        .fit(centered)
        .labels_.astype(np.int64)
    )
    randomized = np.random.default_rng(seed).permutation(groups)
    return groups, randomized


def block_visibility(rows, groups, fraction, generator, device):
    groups = torch.as_tensor(groups, dtype=torch.long, device=device)
    count = int(groups.max()) + 1
    hidden = min(count - 1, max(1, round(count * fraction)))
    order = torch.rand((rows, count), generator=generator, device=device).argsort(dim=1)
    visible = torch.ones((rows, count), device=device)
    visible.scatter_(1, order[:, :hidden], 0)
    return visible[:, groups]
