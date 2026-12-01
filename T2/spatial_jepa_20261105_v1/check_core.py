"""Meaningful invariance, masking, differentiability and identity checks before locking."""
import json
import numpy as np
import torch
from graph_model import GraphEncoder, TransitionHeads, neighbors, geometry_basis
from objectives import groups, normalize_cloud


def main():
    torch.set_num_threads(2)
    torch.manual_seed(41)
    rng = np.random.default_rng(41)
    n, g = 72, 40
    x = torch.from_numpy(rng.normal(size=(n, g)).astype(np.float32))
    c = rng.normal(size=(n, 3)).astype(np.float32)
    ids = torch.from_numpy(neighbors(c, 48))
    model = GraphEncoder(g).eval()
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q[:, 0] *= np.linalg.det(q)
    rotation = torch.from_numpy(q.astype(np.float32))
    c0 = torch.from_numpy(c)
    c1 = c0 @ rotation + torch.tensor([2., -4., 7.])
    with torch.no_grad():
        h0, y0 = model(x, c0, ids)
        h1, y1 = model(x, c1, ids)
    errors = {'scalar_rotation_translation': float((h1 - h0).abs().max()),
              'vector_equivariance': float((y1 - (y0 @ rotation + torch.tensor([2., -4., 7.]))).abs().max())}
    assert errors['scalar_rotation_translation'] < 2e-5
    assert errors['vector_equivariance'] < 2e-5
    order = rng.permutation(n)
    with torch.no_grad():
        hp, yp = model(x[order], c0[order], torch.from_numpy(neighbors(c[order], 48)))
    errors['joint_permutation'] = float((hp - h0[order]).abs().max())
    assert errors['joint_permutation'] < 2e-5
    visible = torch.ones(n)
    visible[:24] = 0
    changed = x.clone()
    changed[:24] += 100 * torch.randn_like(changed[:24])
    with torch.no_grad():
        a, ac = model(x, c0, ids, visible)
        b, bc = model(changed, c0, ids, visible)
    assert torch.equal(a, b) and torch.equal(ac, bc), 'Masked target or halo expression leaked'
    basis0 = torch.from_numpy(geometry_basis(c))
    basis1 = torch.from_numpy(geometry_basis(c @ q.astype(np.float32)))
    errors['geometry_basis_equivariance'] = float((basis1 - basis0 @ rotation).abs().max())
    assert errors['geometry_basis_equivariance'] < 2e-5
    head = TransitionHeads(rng.normal(size=(32, g)).astype(np.float32), 0.75)
    positive_x = x.abs()
    result = head(h0, h0.mean(0)[None], 8.75, 9.5, 5., basis0, positive_x, False, False)
    assert torch.equal(result['x'], positive_x)
    assert result['displacement'].abs().max() == result['growth'].abs().max() == result['logits'].abs().max() == 0
    # A nonzero update must receive finite gradients in each expression/mass/shape/scale output block.
    with torch.no_grad():
        head.output.weight.normal_(0, .03)
    result = head(h0.detach(), h0.mean(0)[None].detach(), 8.75, 9.5, 5., basis0, positive_x)
    weights = result['logits'].softmax(0)
    shape, _ = normalize_cloud(c0 + result['displacement'])
    coords = shape * (150 * result['growth'].mean().exp())
    pairs = (torch.arange(g), (torch.arange(g) + 3) % g)
    losses = groups(result['x'], coords, positive_x.roll(1, 1) + .1, c0 * 180,
                    positive_x.mean(0), weights, torch.randn(12, g) / g**.5,
                    positive_x.mean(0), 20., pairs, torch.cartesian_prod(*[torch.linspace(-2, 2, 5)] * 3))
    losses.sum().backward()
    gradients = head.output.weight.grad
    assert torch.isfinite(gradients).all() and torch.isfinite(losses).all()
    block_norms = [float(gradients[:32].norm()), float(gradients[32:33].norm()),
                   float(gradients[33:38].norm()), float(gradients[38:].norm())]
    assert min(block_norms) > 0
    for shuffled in (False, True):
        graph = neighbors(c, 48, shuffled, rng)
        assert not np.any(graph == np.arange(n)[:, None])
        assert all(len(set(row)) == len(row) for row in graph)
    print(json.dumps({'status': 'passed', 'errors': errors, 'target_halo_expression_isolation': True,
                      'identity_disabled_heads': True, 'all_four_output_blocks_have_finite_nonzero_gradients': block_norms,
                      'groups_finite': losses.detach().tolist()}), flush=True)


if __name__ == '__main__':
    main()
