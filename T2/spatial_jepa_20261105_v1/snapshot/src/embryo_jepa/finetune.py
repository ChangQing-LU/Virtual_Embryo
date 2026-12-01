"""Strict same-panel, same-cohort warm starts for the bounded T2 experiment."""

from pathlib import Path

import numpy as np

from .artifacts import read_json, sha


TRANSFER_METHODS = {"jepa_frozen", "jepa_continue", "jepa_finetune", "jepa_shuffle", "jepa_scratch"}
SPATIAL_METHODS = {"jepa_spatial", "jepa_finetune", "jepa_shuffle", "jepa_scratch"}


def load_parent(spec, populations, config):
    from .models import Representation

    directory = Path(spec["checkpoint"])
    paths = {"model": directory / "model.json", "cohort": directory.parent / "cohort.json",
             "inputs": Path(spec["inputs"])}
    for name, path in paths.items():
        if sha(path) != spec[f"{name}_sha256"]:
            raise ValueError(f"Parent {name} identity changed")
    parent = Representation(directory)
    if parent.meta["method"] != "jepa":
        raise ValueError("This experiment requires an ordinary JEPA parent")
    for key, expected in (("genes", len(populations[0].genes)),
                          ("hidden", config["hidden"]), ("latent", config["latent"])):
        if parent.meta[key] != expected:
            raise ValueError(f"Parent architecture mismatch: {key}")
    genes = read_json(paths["inputs"])["genes"]
    if any(list(p.genes) != genes for p in populations):
        raise ValueError("Parent ordered gene panel mismatch")
    cohort = read_json(paths["cohort"])
    training = read_json(directory / "training.json")
    if training["cohort_sha256"] != sha(paths["cohort"]):
        raise ValueError("Parent training/cohort identity mismatch")
    if training.get("target_used") is not False or cohort.get("target_used") is not False:
        raise ValueError("Parent target exclusion not established")
    if training["config"].get("parent"):
        raise ValueError("Nested parent provenance is not supported in this bounded experiment")
    if [s["source_sha256"] for s in cohort["sources"]] != [p.source_sha for p in populations]:
        raise ValueError("Parent training sources differ from this fold")
    return parent, cohort


def permute_graph(indices, lengths, seed):
    """Relabel graph nodes within each source; preserve topology and degree."""
    rng = np.random.default_rng(seed)
    result = np.empty_like(indices)
    offset = 0
    permutation = np.arange(len(indices))
    for length in lengths:
        ids = offset + rng.permutation(length)
        permutation[offset:offset + length] = ids
        offset += length
    result[permutation] = permutation[indices]
    return result, permutation
