"""Frozen source-only runs for the released P3 training stages."""

from pathlib import Path
import time

import anndata as ad
import numpy as np

from .artifacts import code_manifest, read_json, resources, sha, step, versions, write_json
from .data import Reader, input_manifest


def validate(config):
    task, mode = config["task"], config["mode"]
    if (task, mode) not in {("T1", "forecast"), ("T2", "interp"), ("T2", "extrap")}:
        raise ValueError("Released-data workflow supports T1/T2 only")
    roles = config["history_roles"]
    times = np.asarray(config["times"], dtype=float)
    if len(roles) < 2 or len(set(roles)) != len(roles) or set(roles) != set(config["inputs"]):
        raise ValueError("Inputs must be exactly the distinct historical source roles")
    if "target" in roles or len(times) != len(roles) or not np.isfinite(times).all():
        raise ValueError("Targets are evaluation-only; provide one finite time per source")
    if np.any(np.diff(times) <= 0) or not np.isfinite(config["target_time"]):
        raise ValueError("Times must increase strictly")
    target = config["target_time"]
    if mode == "interp":
        if not times[0] < target < times[-1] or target in times:
            raise ValueError("Interpolation target must be an unobserved interior stage")
    elif target <= times[-1]:
        raise ValueError("Forecast sources must precede target")
    if not 64 <= config["output_cells"] <= 5000:
        raise ValueError("Output size outside bounded workflow")
    if config["source_cells"] is not None and config["source_cells"] < config["output_cells"]:
        raise ValueError("Source cap is smaller than output")
    if not 0 < config["max_memory_gb"] < 50:
        raise ValueError("Memory budget must be below 50 GB")
    seeds = config["seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("Distinct nonnegative output seeds required")
    variants = config["variants"]
    names = [v["name"] for v in variants]
    if not variants or len(set(names)) != len(names) or not any(v["kind"] == "copy" for v in variants):
        raise ValueError("Distinct candidates and an explicit copy control are required")
    if task == "T2":
        from .t2_encoding import validate as validate_encoding
        validate_encoding(config)


def estimate(config, manifest):
    cells = sum(min(len(r["rows"]), config["source_cells"] or len(r["rows"]))
                for r in manifest["roles"].values())
    genes, output = len(manifest["genes"]), config["output_cells"]
    estimated = (1.5e9 + cells * genes * 16 + output * genes * 40 + output**2 * 64) / 1e9
    if estimated >= config["max_memory_gb"]:
        raise MemoryError(f"Estimated {estimated:.2f} GB exceeds {config['max_memory_gb']} GB budget")
    return {"estimated_peak_gb": estimated, "budget_gb": config["max_memory_gb"], "threads": 2}


def verify(run):
    run = Path(run)
    frozen = read_json(run / "FROZEN.json")
    if frozen["code"] != code_manifest() or frozen["environment"] != versions():
        raise ValueError("Code/environment changed during source-only run")
    for filename, key in [("protocol.json", "protocol_sha256"), ("inputs.json", "inputs_sha256")]:
        if sha(run / filename) != frozen[key]:
            raise ValueError(f"Frozen {filename} changed")
    config, manifest = read_json(run / "protocol.json"), read_json(run / "inputs.json")
    generated = read_json(run / "GENERATE_COMPLETE.json")
    if sha(run / "generation_access.jsonl") != generated["generation_access_sha256"]:
        raise ValueError("Source access log changed")
    for record in generated["predictions"]:
        path = run / "predictions" / record["file"]
        for artifact, key in [(path, "sha256"), (path.with_suffix(".json"), "metadata_sha256"),
                              (path.with_suffix(".support.npz"), "support_sha256")]:
            if sha(artifact) != record[key]:
                raise ValueError(f"Modified prediction artifact: {artifact}")
        value = ad.read_h5ad(path)
        if value.shape != (config["output_cells"], len(manifest["genes"])):
            raise ValueError("Invalid prediction dimensions")
        if value.var_names.tolist() != manifest["genes"] or len(value.obs.columns):
            raise ValueError("Invalid output panel/labels")
        if not np.isfinite(value.X).all() or (value.X < 0).any():
            raise ValueError("Invalid output expression")
        if config["task"] == "T2":
            coords = np.asarray(value.obsm["spatial_3D"])
            if coords.shape != (value.n_obs, 3) or not np.isfinite(coords).all():
                raise ValueError("Invalid spatial output")
    for relative, digest in generated["models"].items():
        if sha(run / relative) != digest:
            raise ValueError("Fitted model artifact changed")
    expected = {(v["name"], s) for v in config["variants"] for s in config["seeds"]}
    actual = [(p["method"], p["seed"]) for p in generated["predictions"]]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError("Generated candidate set differs from protocol")
    return {"predictions": len(actual), "verified": True, "training_target_access": False}


def generate(config_path, data_root, run):
    from . import release_t1, release_t2

    config, run = read_json(config_path), Path(run).resolve()
    validate(config)
    if run.exists():
        raise FileExistsError("Use a new run ID; existing runs are immutable")
    manifest = input_manifest(config, data_root)
    budget = estimate(config, manifest)
    run.mkdir(parents=True)
    write_json(run / "protocol.json", config)
    write_json(run / "inputs.json", manifest)
    write_json(run / "FROZEN.json", {
        "code": code_manifest(), "environment": versions(),
        "protocol_sha256": sha(run / "protocol.json"), "inputs_sha256": sha(run / "inputs.json"),
        "resources": budget, "scope": "Released stages; source-only generation; no evaluation target",
    })
    print(f"frozen {run.name}, estimated {budget['estimated_peak_gb']:.2f} GB", flush=True)
    with step(run, "GENERATE"):
        start = time.monotonic()
        reader = Reader(manifest, config["history_roles"], run / "generation_access.jsonl")
        module = release_t1 if config["task"] == "T1" else release_t2
        predictions = module.generate(config, reader, run)
        model_paths = [p for p in (run / "models").rglob("*") if p.is_file()]
        model_paths += [p for p in run.glob("t1_release_*") if p.is_file()]
        write_json(run / "GENERATE_COMPLETE.json", {
            "predictions": predictions,
            "models": {str(p.relative_to(run)): sha(p) for p in model_paths},
            "generation_access_sha256": sha(run / "generation_access.jsonl"), **resources(start),
        })
        checked = verify(run)
        write_json(run / "VERIFIED.json", checked)
    print(f"generated and verified {len(predictions)} predictions", flush=True)
    return predictions
