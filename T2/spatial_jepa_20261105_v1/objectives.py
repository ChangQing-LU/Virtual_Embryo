"""Source-trained differentiable surrogates; official eight metrics remain frozen."""
import torch
from torch.nn import functional as F


def uniform(n, like):
    return torch.full((n,), 1 / n, dtype=like.dtype, device=like.device)


def mmd(a, b, wa=None, wb=None, bandwidth=32.0):
    wa = uniform(len(a), a) if wa is None else wa
    wb = uniform(len(b), b) if wb is None else wb
    aa, bb, ab = torch.cdist(a, a).square(), torch.cdist(b, b).square(), torch.cdist(a, b).square()
    values = []
    for factor in (0.25, 0.5, 1, 2, 4):
        ka, kb, kab = [torch.exp(-d / (bandwidth * factor)) for d in (aa, bb, ab)]
        ka = ka - torch.diag_embed(ka.diag())
        kb = kb - torch.diag_embed(kb.diag())
        va = (wa[:, None] * wa[None, :] * ka).sum() / (1 - wa.square().sum()).clamp_min(1e-5)
        vb = (wb[:, None] * wb[None, :] * kb).sum() / (1 - wb.square().sum()).clamp_min(1e-5)
        values.append(va + vb - 2 * (wa[:, None] * wb[None, :] * kab).sum())
    return torch.stack(values).mean()


def normalize_cloud(c, weights=None):
    weights = uniform(len(c), c) if weights is None else weights
    center = (weights[:, None] * c).sum(0)
    centered = c - center
    rms = (weights * centered.square().sum(1)).sum().clamp_min(1e-8).sqrt()
    return centered / rms, rms


def neighborhood(x, c, mass=None, k=15):
    """Soft spatial neighborhoods with geometry gradients; center included as in local scorer."""
    d = torch.cdist(c, c).square()
    k = min(k, len(c))
    selected = d.topk(min(2 * k, len(c)), largest=False).indices
    radius = d.gather(1, selected[:, k - 1:k]).detach().clamp_min(1e-6)
    weights = torch.exp(-d.gather(1, selected) / radius)
    if mass is not None:
        weights = weights * mass[selected]
    weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-8)
    return (x[selected] * weights[:, :, None]).sum(1)


def expression_change(y, truth, reference, mass, pairs):
    predicted = (mass[:, None] * y).sum(0) - reference
    desired = truth.mean(0) - reference
    magnitude = F.smooth_l1_loss(predicted, desired)
    i, j = pairs
    gap = desired[i] - desired[j]
    ranking = (F.softplus(-gap.sign() * (predicted[i] - predicted[j]) / 0.1) * gap.abs().clamp(max=1)).mean()
    # Reference-controlled correlation surrogate, not a replacement for the true rank-based DCS.
    r = reference - reference.mean()
    def residual(v):
        v = v - v.mean()
        return v - (v @ r) / r.square().sum().clamp_min(1e-8) * r
    p, t = residual(predicted), residual(desired)
    correlation = (p @ t) / (p.square().sum() * t.square().sum()).clamp_min(1e-8).sqrt()
    return magnitude + 0.1 * ranking + 0.05 * (1 - correlation)


def coexpression(y, truth, mass, pairs):
    i, j = pairs
    a = ((y[:, i] - y[:, j]).abs() + 1e-5).sqrt()
    b = ((truth[:, i] - truth[:, j]).abs() + 1e-5).sqrt()
    return ((mass[:, None] * a).sum(0) - b.mean(0)).square().mean()


def shape_surrogates(c, truth_c, mass, grid):
    a, ar = normalize_cloud(c, mass)
    b, br = normalize_cloud(truth_c)
    da, db = torch.pdist(a), torch.pdist(b)
    # CDF surrogate for point-pair Wasserstein; uniform pairs, while occupancy/RMS use learned mass.
    thresholds = torch.linspace(0.05, 4, 40, dtype=a.dtype, device=a.device)
    fa = torch.sigmoid((thresholds[:, None] - da[None, :]) / 0.08).mean(1)
    fb = torch.sigmoid((thresholds[:, None] - db[None, :]) / 0.08).mean(1)
    distance = (fa - fb).abs().mean()
    # Common proper frame established from legal source-stage centroids; soft voxel surrogate.
    def occupancy(z, w):
        kernel = torch.exp(-torch.cdist(z, grid).square() / (2 * 0.22**2))
        return 1 - torch.exp(-len(z) * (w[:, None] * kernel).sum(0))
    oa = occupancy(a, mass)
    ob = occupancy(b, uniform(len(b), b))
    dice = 1 - (2 * (oa * ob).sum() + 1e-6) / (oa.sum() + ob.sum() + 1e-6)
    scale = (ar.log() - br.log()).abs()
    return distance, dice, scale


def groups(y, c, truth, truth_c, reference, mass, pca, mean, bandwidth, pairs, grid):
    projected_a, projected_b = (y - mean) @ pca.T, (truth - mean) @ pca.T
    change = expression_change(y, truth, reference, mass, pairs)
    state = 0.6 * mmd(projected_a, projected_b, mass, bandwidth=bandwidth) + 0.4 * coexpression(y, truth, mass, pairs)
    shape = sum(shape_surrogates(c, truth_c, mass, grid)) / 3
    na, nb = neighborhood(y, c, mass), neighborhood(truth, truth_c)
    niche = mmd((na - mean) @ pca.T, (nb - mean) @ pca.T, mass, bandwidth=bandwidth)
    return torch.stack([change, state, shape, niche])
