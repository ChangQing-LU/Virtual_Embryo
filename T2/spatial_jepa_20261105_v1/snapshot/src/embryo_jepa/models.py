"""Matched PCA/AE/JEPA cohorts, EMA latent prediction and portable checkpoints."""

from copy import deepcopy
from pathlib import Path
import shutil
import time

import numpy as np
from sklearn.decomposition import PCA
import torch
from torch import nn
from torch.nn import functional as F

from .artifacts import array_sha, sha, write_json
from .finetune import TRANSFER_METHODS, SPATIAL_METHODS, load_parent, permute_graph
from .masking import gene_blocks, block_visibility
from ._vendor.matching import neighbors


def spatial_training_neighbors(coords, k):
    """Within-source training rows only; exclude self even at duplicate positions."""
    indices, offset = [], 0
    for cloud in coords:
        local, _ = neighbors(cloud, cloud, np.arange(len(cloud)), k=k)
        indices.append(local + offset)
        offset += len(cloud)
    return np.concatenate(indices)


class Encoder(nn.Module):
    def __init__(self, genes, hidden, latent):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * genes, hidden), nn.GELU(), nn.Linear(hidden, latent))

    def forward(self, x, visible):
        return self.net(torch.cat([x * visible, visible], dim=-1))


def feature_diagnostics(z):
    centered = z.astype(float) - z.mean(0)
    singular = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    energy = singular**2
    if energy.sum() <= 1e-20:
        return {"effective_rank": 0.0, "mean_std": 0.0, "min_std": 0.0}
    p = energy / energy.sum()
    rank = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-30)))))
    return {
        "effective_rank": rank,
        "mean_std": float(centered.std(0).mean()),
        "min_std": float(centered.std(0).min()),
    }


class Representation:
    def __init__(self, directory):
        from .artifacts import read_json

        self.directory = Path(directory)
        self.meta = read_json(self.directory / "model.json")
        for name, digest in self.meta["artifacts"].items():
            if sha(self.directory / name) != digest:
                raise ValueError("Representation checkpoint modified")
        with np.load(self.directory / "transform.npz", allow_pickle=False) as values:
            self.arrays = {k: values[k].copy() for k in values.files}
        self.model = None
        if self.meta["method"] != "pca":
            self.model = Encoder(self.meta["genes"], self.meta["hidden"], self.meta["latent"])
            state = torch.load(self.directory / "encoder.pt", map_location="cpu", weights_only=True)
            self.model.load_state_dict(state, strict=True)
            self.model.eval()

    def transform(self, x):
        a = self.arrays
        blocks = []
        with torch.inference_mode():
            for start in range(0, x.shape[0], 256):
                raw = x[start : start + 256]
                raw = raw.toarray() if hasattr(raw, "toarray") else np.asarray(raw)
                v = ((raw.astype(float) - a["input_mean"]) / a["input_scale"]).astype(np.float32)
                if self.model is None:
                    z = (v.astype(float) - a["pca_mean"]) @ a["pca_components"].T
                else:
                    tensor = torch.from_numpy(v)
                    z = self.model(tensor, torch.ones_like(tensor)).numpy()
                blocks.append((z - a["latent_mean"]) / a["latent_scale"])
        result = np.concatenate(blocks).astype(np.float64)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite representation")
        return result


def fit_representations(populations, config, directory, seed):
    methods = config["methods"]
    supported = {"pca", "ae", "jepa", "jepa_block", "jepa_block_random", "jepa_spatial"}
    supported |= TRANSFER_METHODS
    parent, parent_cohort = None, None
    if set(methods) & TRANSFER_METHODS:
        parent, parent_cohort = load_parent(config["parent"], populations, config)
    if not methods or len(set(methods)) != len(methods) or set(methods) - supported:
        raise ValueError("Unknown or duplicate representation method")
    if set(methods) & SPATIAL_METHODS:
        if type(config.get("spatial_neighbors")) is not int or config["spatial_neighbors"] < 1:
            raise ValueError("Positive integer spatial_neighbors required")
        if not np.isfinite(config.get("spatial_weight", np.nan)) or config["spatial_weight"] <= 0:
            raise ValueError("Positive finite spatial_weight required")
        if any(p.C is None for p in populations):
            raise ValueError("Spatial JEPA requires source coordinates")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(config.get("cohort_seed", seed))
    train_blocks, validation_blocks, cohort, training_coords = [], [], [], []
    count = config["fit_cells_per_source"]
    for pop in populations:
        if count > len(pop.labels):
            raise ValueError("Representation cohort exceeds source capacity")
        ids = rng.choice(len(pop.labels), count, replace=False)
        cut = int(count * 0.8)
        train_blocks.append(pop.dense(ids[:cut]))
        validation_blocks.append(pop.dense(ids[cut:]))
        if set(methods) & SPATIAL_METHODS:
            training_coords.append(pop.C[ids[:cut]])
        cohort.append(
            {
                "source_sha256": pop.source_sha,
                "train_rows": pop.rows[ids[:cut]].tolist(),
                "validation_rows": pop.rows[ids[cut:]].tolist(),
            }
        )
    train, validation = np.concatenate(train_blocks), np.concatenate(validation_blocks)
    mean = train.mean(0, dtype=np.float64)
    scale = np.maximum(train.std(0, dtype=np.float64), 0.1)
    x = ((train - mean) / scale).astype(np.float32)
    v = ((validation - mean) / scale).astype(np.float32)
    dim, hidden = config["latent"], config["hidden"]
    if dim >= min(x.shape):
        raise ValueError("Latent dimension must be smaller than the cohort and panel")
    if parent is not None:
        if (cohort != parent_cohort["sources"] or array_sha(train) != parent_cohort["train_sha256"]
                or array_sha(validation) != parent_cohort["validation_sha256"]):
            raise ValueError("Parent cohort or preprocessed expression changed")
        if not (np.array_equal(mean, parent.arrays["input_mean"])
                and np.array_equal(scale, parent.arrays["input_scale"])):
            raise ValueError("Parent input standardization changed")
        write_json(directory / "parent_audit.json", dict(config["parent"],
                   source_sha256=[p.source_sha for p in populations],
                   ordered_genes=list(populations[0].genes), cohort_identical=True,
                   input_standardization_identical=True, optimizer="new AdamW; not exact resume"))
    write_json(
        directory / "cohort.json",
        {
            "sources": cohort,
            "seed": seed,
            "standardization_fit": "training rows only",
            "target_used": False,
            "train_sha256": array_sha(train),
            "validation_sha256": array_sha(validation),
            "validation_kind": "within-source cell split; not biological replication",
        },
    )
    fitted = {}
    spatial_indices = None
    if training_coords:
        spatial_indices = spatial_training_neighbors(training_coords, config["spatial_neighbors"])
        np.savez_compressed(directory / "spatial_neighbors.npz", indices=spatial_indices)
        write_json(directory / "spatial_neighbors.json", {
            "fit": "within-source training coordinates only; validation and target excluded",
            "self_excluded": True, "neighbors": config["spatial_neighbors"],
            "objective": "masked cell predicts mean EMA latent of spatial neighbors",
            "coordinate_input_to_encoder": False,
        })
    blocks = {}
    if set(config["methods"]) & {"jepa_block", "jepa_block_random"}:
        groups, randomized = gene_blocks(train_blocks, seed)
        blocks = {"jepa_block": groups, "jepa_block_random": randomized}
        np.savez_compressed(directory / "gene_blocks.npz", **blocks)
        write_json(
            directory / "gene_blocks.json",
            {
                "fit": "source-centered training rows only; no validation/target rows",
                "block_sizes": np.bincount(groups).tolist(),
                "random_control": "permute gene membership; preserve exact block sizes",
                "scope": "coexpression masking ablation, not curated pathways or BioM-JEPA reproduction",
            },
        )
    device = torch.device(config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; choose an explicit CPU configuration")
    for method in config["methods"]:
        out = directory / method
        out.mkdir()
        started = time.monotonic()
        if method == "jepa_frozen":
            for path in parent.directory.iterdir():
                if path.is_file():
                    shutil.copy2(path, out / path.name)
            fitted[method] = Representation(out)
            continue
        method_seed = config.get("optimization_seed", seed) if method in TRANSFER_METHODS else seed
        arrays = {"input_mean": mean, "input_scale": scale}
        logs = []
        model = None
        if method == "pca":
            pca = PCA(n_components=dim, svd_solver="randomized", random_state=seed)
            latent = pca.fit_transform(x.astype(float))
            arrays.update(pca_mean=pca.mean_, pca_components=pca.components_)
            diagnostics = {"explained_variance": float(pca.explained_variance_ratio_.sum())}
        else:
            torch.manual_seed(method_seed)  # Matched initialization and mini-batch RNG policy.
            model = Encoder(x.shape[1], hidden, dim).to(device)
            target = deepcopy(model).eval().requires_grad_(False)
            head = nn.Sequential(
                nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, x.shape[1] if method == "ae" else dim)
            ).to(device)
            spatial_head = (
                nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)).to(device)
                if method in SPATIAL_METHODS else None
            )
            warm = method in {"jepa_continue", "jepa_finetune", "jepa_shuffle"}
            if warm:
                model.load_state_dict(parent.model.state_dict(), strict=True)
                states = torch.load(parent.directory / "training_heads.pt", map_location=device,
                                    weights_only=True)
                target.load_state_dict(states["target"], strict=True)
                head.load_state_dict(states["head"], strict=True)
            torch.save(dict(encoder={k: t.detach().cpu() for k, t in model.state_dict().items()},
                            target={k: t.detach().cpu() for k, t in target.state_dict().items()},
                            head={k: t.detach().cpu() for k, t in head.state_dict().items()}),
                       out / "initial_state.pt")
            parameters = list(model.parameters()) + list(head.parameters())
            if spatial_head is not None:
                parameters += list(spatial_head.parameters())
            rate = config.get("finetune_learning_rate", 1e-4) if method in TRANSFER_METHODS else config["learning_rate"]
            groups = [{"params": list(model.parameters()) + list(head.parameters()), "lr": rate}]
            if spatial_head is not None:
                groups.append({"params": list(spatial_head.parameters()),
                               "lr": config.get("spatial_head_learning_rate", rate)})
            optimizer = torch.optim.AdamW(
                groups,
                lr=rate,
                weight_decay=1e-4,
            )
            train_tensor = torch.from_numpy(x).to(device)
            val_tensor = torch.from_numpy(v).to(device)
            method_indices = spatial_indices
            if method == "jepa_shuffle":
                method_indices, permutation = permute_graph(
                    spatial_indices, [len(b) for b in train_blocks], method_seed + 41)
                np.savez_compressed(out / "shuffled_graph.npz", indices=method_indices,
                                    permutation=permutation)
            neighbor_tensor = (
                torch.from_numpy(method_indices).to(device) if spatial_head is not None else None
            )
            generator = torch.Generator(device=device).manual_seed(method_seed + 17)
            mask_generator = torch.Generator(device=device).manual_seed(method_seed + 29)
            for iteration in range(config["steps"]):
                rows = torch.randint(len(x), (config["batch_size"],), generator=generator, device=device)
                batch = train_tensor[rows]
                visible = (
                    block_visibility(
                        len(batch), blocks[method], config["mask_fraction"], mask_generator, device
                    )
                    if method in blocks
                    else (
                        torch.rand(batch.shape, generator=mask_generator, device=device)
                        >= config["mask_fraction"]
                    ).float()
                )
                encoded = model(batch, torch.ones_like(batch) if method == "ae" else visible)
                prediction = head(encoded)
                if method == "ae":
                    loss = F.mse_loss(prediction, batch)
                    prediction_loss, variance_loss = loss, loss.detach() * 0
                    covariance_loss = loss.detach() * 0
                else:
                    with torch.no_grad():
                        desired = target(batch, torch.ones_like(batch))
                    prediction_loss = F.mse_loss(
                        F.layer_norm(prediction, (dim,)), F.layer_norm(desired, (dim,))
                    )
                    # Explicit anti-collapse term; not claimed to be an exact I-JEPA reproduction.
                    full = model(batch, torch.ones_like(batch))
                    variance_loss = F.relu(1 - torch.sqrt(full.var(0, unbiased=False) + 1e-4)).mean()
                    centered = full - full.mean(0)
                    covariance = centered.T @ centered / (len(full) - 1)
                    off_diagonal = covariance - torch.diag(torch.diagonal(covariance))
                    covariance_loss = off_diagonal.square().sum() / dim
                    loss = (
                        prediction_loss
                        + config["variance_weight"] * variance_loss
                        + config["covariance_weight"] * covariance_loss
                    )
                spatial_loss = loss.detach() * 0
                if spatial_head is not None:
                    with torch.no_grad():
                        neighbor_x = train_tensor[neighbor_tensor[rows]].flatten(0, 1)
                        neighbor_z = target(neighbor_x, torch.ones_like(neighbor_x))
                        neighbor_mean = neighbor_z.reshape(len(batch), config["spatial_neighbors"], dim).mean(1)
                    spatial_loss = F.mse_loss(
                        F.layer_norm(spatial_head(encoded), (dim,)), F.layer_norm(neighbor_mean, (dim,))
                    )
                    loss = loss + config["spatial_weight"] * spatial_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Training loss became nonfinite")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(parameters, 5.0)
                optimizer.step()
                with torch.no_grad():
                    for teacher, student in zip(target.parameters(), model.parameters()):
                        teacher.mul_(config["ema"]).add_(student, alpha=1 - config["ema"])
                if iteration % 20 == 0 or iteration == config["steps"] - 1:
                    logs.append(
                        {
                            "step": iteration + 1,
                            "loss": float(loss.detach().cpu()),
                            "prediction_loss": float(prediction_loss.detach().cpu()),
                            "variance_loss": float(variance_loss.detach().cpu()),
                            "covariance_loss": float(covariance_loss.detach().cpu()),
                            "spatial_loss": float(spatial_loss.detach().cpu()),
                        }
                    )
            model.eval()
            with torch.inference_mode():
                latent = np.concatenate(
                    [model(t, torch.ones_like(t)).cpu().numpy() for t in train_tensor.split(256)]
                )
                val_z = model(val_tensor, torch.ones_like(val_tensor))
                diagnostics = {"validation": feature_diagnostics(val_z.cpu().numpy())}
                if method == "ae":
                    diagnostics["validation_reconstruction_mse"] = float(
                        F.mse_loss(head(val_z), val_tensor).cpu()
                    )
                else:
                    vis = (
                        block_visibility(
                            len(val_tensor), blocks[method], config["mask_fraction"], mask_generator, device
                        )
                        if method in blocks
                        else (
                            torch.rand(val_tensor.shape, generator=mask_generator, device=device)
                            >= config["mask_fraction"]
                        ).float()
                    )
                    pred = head(model(val_tensor, vis))
                    desired = target(val_tensor, torch.ones_like(val_tensor))
                    diagnostics["validation_latent_mse"] = float(
                        F.mse_loss(F.layer_norm(pred, (dim,)), F.layer_norm(desired, (dim,))).cpu()
                    )
            torch.save({k: t.detach().cpu() for k, t in model.state_dict().items()}, out / "encoder.pt")
            if spatial_head is not None:
                torch.save({k: t.detach().cpu() for k, t in spatial_head.state_dict().items()},
                           out / "spatial_head.pt")
            torch.save(
                {
                    "target": {k: t.detach().cpu() for k, t in target.state_dict().items()},
                    "head": {k: t.detach().cpu() for k, t in head.state_dict().items()},
                },
                out / "training_heads.pt",
            )
        stats = feature_diagnostics(latent)
        if stats["effective_rank"] < config["minimum_effective_rank"] or stats["mean_std"] < 0.001:
            raise RuntimeError(f"{method} representation collapsed: {stats}")
        arrays.update(latent_mean=latent.mean(0), latent_scale=np.maximum(latent.std(0), 0.01))
        np.savez_compressed(out / "transform.npz", **arrays)
        write_json(
            out / "training.json",
            {
                "config": config,
                "seed": seed,
                "history": logs,
                "diagnostics": diagnostics,
                "train_latent": stats,
                "target_used": False,
                "optimization_seed": method_seed,
                "elapsed_seconds": time.monotonic() - started,
                "parent_model_sha256": config["parent"]["model_sha256"] if method in TRANSFER_METHODS else None,
                "initialization": "parent" if method in {"jepa_continue", "jepa_finetune", "jepa_shuffle"} else "random",
                "cohort_sha256": sha(directory / "cohort.json"),
            },
        )
        artifacts = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
        write_json(
            out / "model.json",
            {"method": method, "genes": x.shape[1], "hidden": hidden, "latent": dim, "artifacts": artifacts},
        )
        fitted[method] = Representation(out)
    return fitted
