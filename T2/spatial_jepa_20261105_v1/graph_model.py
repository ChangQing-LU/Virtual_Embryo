"""Small invariant graph latents and equivariant coordinate updates; CPU friendly."""
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial import cKDTree


def neighbors(c, k=48, shuffled=False, rng=None):
    n = len(c)
    if n < 3:
        raise ValueError('A graph needs at least three points')
    k = min(k, n - 1)
    if shuffled:
        rng = np.random.default_rng(1) if rng is None else rng
        ids = np.empty((n, k), dtype=np.int64)
        for i in range(n):
            ids[i] = (i + 1 + rng.choice(n - 1, k, replace=False)) % n
        return ids
    _, ids = cKDTree(c).query(c, k=k + 1, workers=1)
    # Exclude own identity even at coincident coordinates.
    rank = np.argsort(ids == np.arange(n)[:, None], axis=1, kind='stable')[:, :k]
    return np.take_along_axis(ids, rank, axis=1)


def geometry_basis(c, ids=None):
    c = np.asarray(c, dtype=np.float32)
    if ids is None:
        ids = neighbors(c, 60)
    covariance = c.T @ c / len(c)
    return np.stack([c, c @ covariance, c @ covariance @ covariance,
                     c[ids[:, :min(15, ids.shape[1])]].mean(1) - c,
                     c[ids].mean(1) - c], axis=1).astype(np.float32)


class GraphEncoder(nn.Module):
    def __init__(self, genes, width=64):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(genes + 1, width), nn.GELU(), nn.Linear(width, width))
        self.messages = nn.ModuleList([nn.Sequential(nn.Linear(2 * width + 9, width), nn.GELU(),
                                                     nn.Linear(width, width), nn.GELU()) for _ in range(2)])
        self.updates = nn.ModuleList([nn.Sequential(nn.Linear(3 * width, width), nn.GELU(),
                                                    nn.Linear(width, width)) for _ in range(2)])
        self.vector = nn.ModuleList([nn.Linear(width, 1) for _ in range(2)])
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(2)])
        self.register_buffer('radial_rates', torch.linspace(0.25, 4, 8))

    def initial(self, x, visible):
        return self.input(torch.cat([x * visible[:, None], visible[:, None]], -1))

    def update(self, layer, h, c, ids, visible, query=None):
        q = torch.arange(len(h), device=h.device) if query is None else query
        j = ids[q]
        relative = c[q, None, :] - c[j]
        d2 = relative.square().sum(-1)
        radius = d2[:, -1:].detach().clamp_min(1e-8)
        radial = torch.exp(-d2[:, :, None] / radius[:, :, None] * self.radial_rates)
        absolute = radius.sqrt().log().clamp(-12, 4)[:, :, None].expand(-1, j.shape[1], -1)
        message = self.messages[layer](torch.cat([h[q, None, :].expand(-1, j.shape[1], -1),
                                                  h[j], radial, absolute], -1))
        valid = visible[j, None]
        small = min(12, j.shape[1])
        near = (message[:, :small] * valid[:, :small]).sum(1) / valid[:, :small].sum(1).clamp_min(1)
        wide = (message * valid).sum(1) / valid.sum(1).clamp_min(1)
        next_h = self.norms[layer](h[q] + self.updates[layer](torch.cat([h[q], near, wide], -1)))
        coefficient = self.vector[layer](message).tanh() * valid
        delta = (relative * coefficient).sum(1) / valid.sum(1).clamp_min(1)
        return next_h, c[q] + 0.02 * delta

    def forward(self, x, c, ids, visible=None):
        visible = torch.ones(len(x), device=x.device) if visible is None else visible
        h = self.initial(x, visible)
        for layer in range(2):
            h, c = self.update(layer, h, c, ids, visible)
        return h, c


@torch.inference_mode()
def encode_full(model, x, c, mean, scale, chunk=512, shuffled=False, seed=0):
    model.eval()
    c = torch.from_numpy(np.asarray(c, dtype=np.float32))
    ids = torch.from_numpy(neighbors(c.numpy(), 48, shuffled, np.random.default_rng(seed)))
    visible = torch.ones(len(c))
    h = torch.cat([model.initial(torch.from_numpy(((x[i:i + chunk] - mean) / scale).astype(np.float32)),
                                visible[i:i + chunk]) for i in range(0, len(x), chunk)])
    for layer in range(2):
        pieces = [model.update(layer, h, c, ids, visible, torch.arange(i, min(i + chunk, len(x))))
                  for i in range(0, len(x), chunk)]
        h, c = [torch.cat(v) for v in zip(*pieces)]
    return h.numpy().copy()


def fit_graph(stages, mean, scale, pca, pca_scale, seed, kind, steps, patch_size=128):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 171)
    model = GraphEncoder(len(mean))
    teacher = deepcopy(model).requires_grad_(False)
    predictor = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64))
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(predictor.parameters()), lr=5e-4, weight_decay=1e-4)
    trees = [cKDTree(s['u'][s['space_train']]) for s in stages]
    history = []
    for step in range(steps):
        stage_index = int(rng.integers(len(stages)))
        s = stages[stage_index]
        pool = s['space_train']
        center = int(rng.integers(len(pool)))
        _, local = trees[stage_index].query(s['u'][pool[center]], k=patch_size)
        rows = pool[local]
        raw = s['x'][rows]
        x = torch.from_numpy(((raw - mean) / scale).astype(np.float32))
        c = torch.from_numpy(s['u'][rows].astype(np.float32))
        ids = torch.from_numpy(neighbors(c.numpy(), 48, kind == 'shuffled', rng))
        distance = np.linalg.norm(c.numpy() - c.numpy()[0], axis=1)
        ordered = np.argsort(distance)
        target_rows, halo = ordered[:16], ordered[:32]
        visible = torch.ones(len(x))
        visible[halo] = 0
        h, _ = model(x, c, ids, visible)
        prediction = predictor(h[target_rows])
        if kind == 'direct':
            desired = torch.from_numpy((((raw - mean) / scale) @ pca.T / pca_scale).astype(np.float32))[target_rows]
        else:
            with torch.no_grad():
                desired, _ = teacher(x, c, ids)
                desired = F.layer_norm(desired[target_rows], (64,))
        variance = F.relu(0.5 - (h.var(0, unbiased=False) + 1e-4).sqrt()).mean()
        centered = h - h.mean(0)
        covariance = centered.T @ centered / max(len(h) - 1, 1)
        off = covariance - covariance.diag().diag()
        loss = F.mse_loss(F.layer_norm(prediction, (64,)), desired) + 0.2 * variance + 0.01 * off.square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite graph loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(list(model.parameters()) + list(predictor.parameters()), 5)
        optimizer.step()
        with torch.no_grad():
            for t, v in zip(teacher.parameters(), model.parameters()):
                t.lerp_(v, 0.01)
        if step % 100 == 0 or step + 1 == steps:
            history.append({'step': step + 1, 'loss': float(loss.detach()), 'variance_penalty': float(variance.detach())})
    return model.eval(), history


class TransitionHeads(nn.Module):
    def __init__(self, program_basis, span):
        super().__init__()
        self.span = float(span)
        self.register_buffer('program_basis', torch.as_tensor(program_basis, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(64 * 2 + 3, 64), nn.GELU(), nn.Linear(64, 48), nn.GELU())
        self.latent = nn.Linear(48, 64)
        nn.init.zeros_(self.latent.weight)
        nn.init.zeros_(self.latent.bias)
        self.readout = nn.Sequential(nn.Linear(48 + 64, 64), nn.GELU())
        self.output = nn.Linear(64, 32 + 1 + 5 + 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, h, global_h, age, target_age, log_rms, basis, x, expression=True, geometry=True):
        dt = torch.as_tensor((target_age - age) / self.span, dtype=h.dtype, device=h.device)
        dt = dt.expand(len(h))
        age_vector = torch.as_tensor(age, dtype=h.dtype, device=h.device).expand(len(h))
        rms_vector = torch.as_tensor(log_rms, dtype=h.dtype, device=h.device).expand(len(h))
        global_h = global_h.expand(len(h), -1)
        context = self.net(torch.cat([h, global_h, ((age_vector - 8) / 2)[:, None],
                                      dt[:, None], (rms_vector / 6)[:, None]], -1))
        future_h = h + 0.5 * self.latent(context).tanh() * dt[:, None]
        state = self.output(self.readout(torch.cat([context, future_h], -1)))
        if expression:
            delta = (0.15 * state[:, :32].tanh() * dt[:, None]) @ self.program_basis
            y = (x + delta).clamp_min(0)
            counts = torch.expm1(y)
            library = torch.expm1(x).sum(1, keepdim=True)
            y = torch.log1p(counts * library / counts.sum(1, keepdim=True).clamp_min(1e-6))
            logits = 0.7 * state[:, 32].tanh() * dt
        else:
            y, logits = x, torch.zeros_like(dt)
        if geometry:
            coefficients = 0.15 * state[:, 33:38].tanh() * dt[:, None]
            displacement = (coefficients[:, :, None] * basis).sum(1)
            # Separate scale from normalized form. No hard clipping of state changes.
            growth = 0.4 * state[:, 38].tanh() * dt
        else:
            displacement, growth = torch.zeros_like(basis[:, 0]), torch.zeros_like(dt)
        return {'x': y, 'logits': logits, 'displacement': displacement,
                'growth': growth, 'state': state, 'future_h': future_h}
