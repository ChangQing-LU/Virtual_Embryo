"""Freeze, generate and verify explicitly configured task runs."""

from pathlib import Path
import time

import anndata as ad
import numpy as np

from .artifacts import code_manifest, read_json, write_json, sha, versions, locked_run, step, resources
from .data import input_manifest, Reader


COMMON = {
    "name",
    "task",
    "mode",
    "panel",
    "inputs",
    "source_cells",
    "source_seed",
    "output_cells",
    "seeds",
    "evaluation_cells",
    "evaluation_scope",
    "methods",
    "paired_controls",
    "max_memory_gb",
}
EXTRA = {
    "T1": {"times", "composition", "strength", "gain_cap"},
    "T2": {
        "times",
        "minimum_cells",
        "neighbors",
        "representation",
        "training_seed",
        "strength",
        "gain_cap",
        "radius_strength",
    },
    "T3": {"minimum_cells", "strength", "max_log_shift"},
}
METHODS = {
    ("T1", "forecast"): {"copy_uniform", "A00", "A10", "A01", "A11_within"},
    ("T1", "persistence"): {"copy_uniform"},
    ("T2", "interp"): {
        "copy",
        "mixture",
        "raw_pca",
        "pca",
        "ae",
        "jepa",
        "local_linear",
        "jepa_block",
        "jepa_block_random",
    },
    ("T2", "extrap"): {"copy", "radius", "supported_delta"},
    ("T3", "cell_holdout"): {"wt_identity", "state_shift"},
    ("T3", "transfer"): {"wt_identity", "state_shift"},
}


def validate(config):
    task, mode = config["task"], config["mode"]
    if (task, mode) not in METHODS:
        raise ValueError("Unknown task/mode")
    if set(config) != COMMON | EXTRA[task]:
        raise ValueError(f"Missing/unknown protocol fields: {set(config) ^ (COMMON | EXTRA[task])}")
    if not config["methods"] or len(set(config["methods"])) != len(config["methods"]):
        raise ValueError("Methods must be unique and nonempty")
    if set(config["methods"]) - METHODS[task, mode]:
        raise ValueError("Method not implemented for this task/mode")
    floor = {"T1": "copy_uniform", "T2": "copy", "T3": "wt_identity"}[task]
    if floor not in config["methods"] or (
        task == "T2" and mode == "interp" and "mixture" not in config["methods"]
    ):
        raise ValueError("Explicit copy/mixture controls are required")
    if not 64 <= config["output_cells"] <= 5000 or not 64 <= config["evaluation_cells"] <= 2000:
        raise ValueError("Development output/evaluation size outside supported bounds")
    if config["source_cells"] is not None and config["source_cells"] < config["output_cells"]:
        raise ValueError("Source cap smaller than output population")
    if not 0 < config["max_memory_gb"] < 50:
        raise ValueError("Local runs require a memory budget below 50 GB; submit heavier jobs")
    if (
        not config["seeds"]
        or len(config["seeds"]) != len(set(config["seeds"]))
        or any(type(s) is not int or s < 0 for s in config["seeds"])
    ):
        raise ValueError("Nonnegative unique integer seeds required")
    if any(len(p) != 2 or set(p) - set(config["methods"]) for p in config["paired_controls"]):
        raise ValueError("Invalid paired comparison")
    roles = set(config["inputs"]) - {"target"}
    expected = (
        ({"a", "b"} if mode == "forecast" else {"a"})
        if task == "T1"
        else ({"a", "b"} if task == "T2" else {"train_wt", "train_ko", "query_wt"})
    )
    if roles != expected:
        raise ValueError(f"Generation roles must be exactly {expected}")
    if task in {"T1", "T2"}:
        times = config["times"]
        if len(times) != 3 or not np.isfinite(times).all() or times[1] <= times[0]:
            raise ValueError("Ordered finite time endpoints required")
        if mode == "interp" and not times[0] < times[2] < times[1]:
            raise ValueError("Interpolation target outside endpoints")
        if mode in {"forecast", "extrap"} and times[2] <= times[1]:
            raise ValueError("Forecast must be after the latest input")
    if task == "T2":
        r = config["representation"]
        keys = {
            "fit_cells_per_source",
            "latent",
            "hidden",
            "steps",
            "batch_size",
            "learning_rate",
            "mask_fraction",
            "ema",
            "variance_weight",
            "covariance_weight",
            "minimum_effective_rank",
            "device",
        }
        if set(r) != keys:
            raise ValueError("Unknown/missing representation config")
        if not 0 < r["mask_fraction"] < 1 or not 0 < r["ema"] < 1:
            raise ValueError("Invalid mask/EMA")
        if not 1 <= r["steps"] <= 2000 or not 32 <= r["batch_size"] <= 512:
            raise ValueError("Training size requires a separate scheduled-job protocol")
        if r["device"] not in {"cpu", "cuda:0", "cuda:1", "cuda:2", "cuda:3"}:
            raise ValueError("Select an explicit CPU or CUDA device")
        if config["neighbors"] < 1 or config["minimum_cells"] < 1:
            raise ValueError("Invalid neighborhood/state support")
    if task == "T3" and mode == "cell_holdout":
        if "target" not in config["inputs"] or not config["inputs"]["target"].get("partition"):
            raise ValueError("Same-KO diagnostic requires an explicit target row partition")


def estimate(config, manifest):
    genes = len(manifest["genes"])
    cells = sum(
        min(len(r["rows"]), config["source_cells"] or len(r["rows"]))
        for name, r in manifest["roles"].items()
        if name != "target"
    )
    n = config["output_cells"]
    # Sparse source loading plus temporary arrays; deliberately conservative for dense RNA.
    source_bytes = cells * genes * 4 * 4
    score_bytes = (2 * config["evaluation_cells"] + 3 * n) * genes * 8 * 2
    pair_bytes = max(n, config["evaluation_cells"]) ** 2 * 8 * 8
    variogram_bytes = min(1500, max(n, config["evaluation_cells"])) * 20000 * 8 * 4
    total = (1_500_000_000 + source_bytes + score_bytes + pair_bytes + variogram_bytes) / 1e9
    if total >= min(50, config["max_memory_gb"]):
        raise MemoryError(
            f"Estimated {total:.2f} GB exceeds local budget; reduce the explicit config or submit a job"
        )
    return {
        "estimated_peak_gb": total,
        "budget_gb": config["max_memory_gb"],
        "threads": 2,
        "estimate_is_measurement": False,
    }


def freeze(config_path, data_root, run):
    config = read_json(config_path)
    validate(config)
    run = Path(run).resolve()
    if run.exists():
        raise FileExistsError("Run directory exists; use a new run ID")
    manifest = input_manifest(config, data_root)
    budget = estimate(config, manifest)
    run.mkdir(parents=True)
    write_json(run / "protocol.json", config)
    write_json(run / "inputs.json", manifest)
    write_json(
        run / "FROZEN.json",
        {
            "schema": 1,
            "code": code_manifest(),
            "environment": versions(),
            "protocol_sha256": sha(run / "protocol.json"),
            "inputs_sha256": sha(run / "inputs.json"),
            "resources": budget,
        },
    )
    print(f"frozen {run}; estimated peak {budget['estimated_peak_gb']:.2f} GB", flush=True)


def generate(run):
    from . import baselines

    run = Path(run).resolve()
    config, manifest = locked_run(run)
    with step(run, "GENERATE"):
        start = time.monotonic()
        reader = Reader(manifest, set(manifest["roles"]) - {"target"}, run / "generation_access.jsonl")
        predictions = {"T1": baselines.t1, "T2": baselines.t2, "T3": baselines.t3}[config["task"]](
            config, reader, run
        )
        expected = {(m, s) for m in config["methods"] for s in config["seeds"]}
        if {(p["method"], p["seed"]) for p in predictions} != expected or len(predictions) != len(expected):
            raise AssertionError("Generated candidate set differs from frozen protocol")
        models = {str(p.relative_to(run)): sha(p) for p in (run / "models").rglob("*") if p.is_file()}
        write_json(
            run / "GENERATE_COMPLETE.json",
            {
                "predictions": predictions,
                "models": models,
                "generation_access_sha256": sha(run / "generation_access.jsonl"),
                **resources(start),
            },
        )
        print(f"generated {len(predictions)} immutable candidates", flush=True)


def verify(run):
    run = Path(run).resolve()
    config, manifest = locked_run(run)
    generated = read_json(run / "GENERATE_COMPLETE.json")
    if sha(run / "generation_access.jsonl") != generated["generation_access_sha256"]:
        raise ValueError("Generation access log changed")
    for record in generated["predictions"]:
        path = run / "predictions" / record["file"]
        for artifact, key in [
            (path, "sha256"),
            (path.with_suffix(".json"), "metadata_sha256"),
            (path.with_suffix(".support.npz"), "support_sha256"),
        ]:
            if sha(artifact) != record[key]:
                raise ValueError(f"Artifact changed: {artifact}")
        a = ad.read_h5ad(path)
        if a.shape != (config["output_cells"], len(manifest["genes"])):
            raise ValueError("Prediction dimensions changed")
        if a.var_names.tolist() != manifest["genes"] or len(a.obs.columns):
            raise ValueError("Output genes or label-free contract violated")
        if not np.isfinite(a.X).all() or np.any(a.X < 0):
            raise ValueError("Invalid output expression")
    for file, digest in generated["models"].items():
        if sha(run / file) != digest:
            raise ValueError("Model artifact modified")
    for seed in config["seeds"]:
        if config["task"] == "T2" and config["mode"] == "interp":
            group = [p for p in generated["predictions"] if p["seed"] == seed and p["method"] != "copy"]
            if len({p["qc"]["expression_sha256"] for p in group}) != 1:
                raise AssertionError("T2 representation comparison changed expression carriers")
            if len({p["qc"]["coordinate_multiset_sha256"] for p in group}) != 1:
                raise AssertionError("T2 representation comparison changed geometry")
    if (run / "EVALUATE_COMPLETE.json").exists():
        receipt = read_json(run / "EVALUATE_COMPLETE.json")
        if sha(run / "SCORES.json") != receipt["scores_sha256"]:
            raise ValueError("Scores changed")
    print(
        f"verified {len(generated['predictions'])} predictions and {len(generated['models'])} model artifacts",
        flush=True,
    )
    return {"predictions": len(generated["predictions"]), "models": len(generated["models"]), "passed": True}
