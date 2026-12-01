"""Fold-specific JEPA features for paired T2 spatial assignment experiments."""

from pathlib import Path
import hashlib

import numpy as np

from .artifacts import sha, write_json
from .models import fit_representations
from .finetune import TRANSFER_METHODS, SPATIAL_METHODS
from .spatial import raw_pca_features


ENCODERS = {"raw_pca", "pca", "ae", "jepa", "jepa_spatial", "jepa_block", "jepa_block_random"}

ENCODERS |= TRANSFER_METHODS


def validate(config):
    variants = [v for v in config["variants"] if v["kind"] == "representation_match"]
    if not variants:
        return
    if any(v.get("encoder") not in ENCODERS for v in variants):
        raise ValueError("Unknown T2 encoder")
    for v in variants:
        if v.get("field", "mean") not in {"mean", "linear"}:
            raise ValueError("Unknown local spatial field")
        strength = v.get("latent_trend_strength", 0.5)
        if not isinstance(strength, (int, float)) or not np.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("latent_trend_strength must be in [0, 1]")
    r = config["representation"]
    if any(v["encoder"] in TRANSFER_METHODS for v in variants):
        if not isinstance(r.get("parent"), dict):
            raise ValueError("Explicit parent identity is required")
        for key in ("finetune_learning_rate", "spatial_head_learning_rate"):
            if not np.isfinite(r.get(key, np.nan)) or r[key] <= 0:
                raise ValueError(f"Positive finite {key} required")
    for key, low, high in [("latent", 2, 256), ("hidden", 4, 1024), ("steps", 1, 2000),
                           ("batch_size", 2, 512), ("fit_cells_per_source", 10, 6000)]:
        if type(r.get(key)) is not int or not low <= r[key] <= high:
            raise ValueError(f"Invalid bounded representation parameter: {key}")
    for key in ("learning_rate", "minimum_effective_rank", "variance_weight", "covariance_weight"):
        if not np.isfinite(r.get(key, np.nan)) or r[key] <= 0:
            raise ValueError(f"Positive finite representation parameter required: {key}")
    if not 0 < r.get("mask_fraction", 0) < 1 or not 0 < r.get("ema", 0) < 1:
        raise ValueError("Mask fraction and EMA must be inside (0, 1)")
    if r.get("device") != "cpu":
        raise ValueError("This bounded T2 workflow uses explicit CPU training")
    if any(v["encoder"] in SPATIAL_METHODS for v in variants):
        k = r.get("spatial_neighbors")
        if type(k) is not int or not 1 <= k < int(0.8 * r["fit_cells_per_source"]):
            raise ValueError("Spatial neighbors must fit the training cohort")
        if not np.isfinite(r.get("spatial_weight", np.nan)) or r["spatial_weight"] <= 0:
            raise ValueError("Positive finite spatial_weight required")


def fit(populations, config, directory):
    """Fit a shared cohort; optional parent must match the exact fold and ordered panel."""
    validate(config)
    directory = Path(directory)
    requested = list(dict.fromkeys(v["encoder"] for v in config["variants"]
                                   if v["kind"] == "representation_match"))
    features, metadata = {}, {}
    settings = config["representation"]
    seed = config.get("training_seed", 11)
    trained = [name for name in requested if name != "raw_pca"]
    if trained:
        models = fit_representations(populations, dict(settings, methods=trained), directory, seed)
        for name, model in models.items():
            features[name] = [model.transform(p.X) for p in populations]
            metadata[name] = {
                "encoder": name, "training_seed": seed,
                "checkpoint": str(model.directory.relative_to(directory.parent)),
                "model_sha256": sha(model.directory / "model.json"),
                "cohort_sha256": sha(directory / "cohort.json"),
            }
    else:
        directory.mkdir(parents=True, exist_ok=False)
    if "raw_pca" in requested:
        features["raw_pca"] = raw_pca_features(
            *populations, settings["latent"], settings["fit_cells_per_source"], seed
        )
        metadata["raw_pca"] = {"encoder": "raw_pca", "training_seed": seed,
                               "cohort": "unstandardized endpoint-balanced strong control"}
    for name, values in features.items():
        with (directory / f"{name}_features.npz").open("xb") as handle:
            np.savez_compressed(handle, first=values[0], second=values[1])
        metadata[name].update(
            source_sha256=[p.source_sha for p in populations], target_used=False,
            dimensions=values[0].shape[1], panel_sha256_of_names=hashlib.sha256(
                "\n".join(populations[0].genes).encode()).hexdigest(),
        )
    write_json(directory / "FEATURES.json", metadata)
    return features, metadata
