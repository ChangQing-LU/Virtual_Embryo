"""Immutable, appendable evaluation of predictions against released T1/T2 targets.

``prepare(protocol, output)`` freezes a cohort and probe independently of any
generation run. ``score_predictions(context_or_output, records)`` appends named
predictions to that cohort. ``evaluate(protocol, output)`` combines both steps.
The optional published anchors reproduce only the normalization formula, not
the organizer's unpublished sampling or an official leaderboard score.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re

import anndata as ad
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .artifacts import ROOT, jsonable, read_json, sha, write_json
from .evaluation import WEIGHTS, local_score, metric_loader, oriented


SCOPE = (
    "Local evaluation on released targets; neither local nor published-anchor "
    "scores are official leaderboard scores. Cells are unpaired populations; "
    "no source-target cell correspondence is assumed."
)


def _digest(value):
    return hashlib.sha256(
        json.dumps(jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _identity():
    paths = sorted((ROOT / "src/embryo_jepa/_vendor/veckit").rglob("*.py"))
    paths += [Path(__file__), ROOT / "src/embryo_jepa/evaluation.py", ROOT / "src/embryo_jepa/artifacts.py"]
    return {
        "code": {str(p.relative_to(ROOT)): sha(p) for p in paths},
        "environment": {
            p: importlib.metadata.version(p)
            for p in ["numpy", "scipy", "anndata", "h5py", "pandas", "scikit-learn"]
        },
    }


def _protocol(protocol):
    p = json.loads(json.dumps(jsonable({k: v for k, v in protocol.items() if k != "predictions"})))
    required = {"task", "panel", "target", "reference"}
    allowed = required | {
        "truth_cells", "reference_cells", "evaluation_seed", "metric_seed", "anchors",
        "name", "board", "scope", "paired_controls",
    }
    if required - set(p) or set(p) - allowed or p["task"] not in {"T1", "T2"}:
        raise ValueError("Explicit T1/T2 panel, target and reference protocol required")
    for key in ("panel", "target", "reference"):
        path = Path(p[key])
        if not path.is_absolute() or not path.is_file():
            raise ValueError(f"{key} must be an existing absolute file path")
        p[key] = str(path.resolve())
    for key, default in (("truth_cells", 1024), ("reference_cells", 2000)):
        p.setdefault(key, default)
        if type(p[key]) is not int or not 32 <= p[key] <= 2000:
            raise ValueError(f"{key} must be an integer between 32 and 2000")
    for key in ("evaluation_seed", "metric_seed"):
        p.setdefault(key, 0)
        if type(p[key]) is not int or p[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if p.get("anchors") is not None:
        for metric in WEIGHTS[p["task"]]:
            anchor = p["anchors"].get(metric, {})
            if set(anchor) != {"floor", "ceiling"} or not all(
                isinstance(v, (int, float)) and np.isfinite(v) for v in anchor.values()
            ):
                raise ValueError(f"Invalid published anchors for {metric}")
    if any(len(pair) != 2 or not all(isinstance(v, str) for v in pair) for pair in p.get("paired_controls", [])):
        raise ValueError("paired_controls must contain pairs of prediction names")
    return p


@contextmanager
def _lock(output):
    lock = output / ".evaluation-active"
    with lock.open("x") as handle:
        handle.write("independent release evaluation\n")
    try:
        yield
    finally:
        lock.unlink()


def _save_npz(path, **arrays):
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("xb") as handle:
        np.savez(handle, **arrays)
    temporary.rename(path)


def _read(path, genes, rows, spatial, prediction=False):
    value = ad.read_h5ad(path, backed="r")
    try:
        if not value.var_names.is_unique or set(genes) - set(value.var_names):
            raise ValueError(f"Missing/duplicate panel genes: {path}")
        if prediction and (value.var_names.tolist() != genes or "celltype" in value.obs):
            raise ValueError("Prediction must have the exact panel order and no celltype labels")
        if rows is None:
            rows = np.arange(value.n_obs, dtype=np.int64)
        indices = value.var_names.get_indexer(genes)
        x = np.empty((len(rows), len(genes)), dtype=np.float32)
        for start in range(0, len(rows), 128):
            block = value.X[rows[start : start + 128], :]
            block = block[:, indices]
            x[start : start + block.shape[0]] = block.toarray() if sparse.issparse(block) else block
        c = np.empty((0, 3), dtype=np.float64)
        if spatial:
            if "spatial_3D" not in value.obsm:
                raise ValueError(f"Missing spatial_3D: {path}")
            c = np.asarray(value.obsm["spatial_3D"][rows], dtype=np.float64)
            if c.ndim != 2 or c.shape != (len(rows), 3) or not np.isfinite(c).all():
                raise ValueError(f"Invalid spatial_3D: {path}")
        labels = (
            value.obs["celltype"].iloc[rows].astype(str).to_numpy(dtype=str)
            if "celltype" in value.obs else np.full(len(rows), "unknown")
        )
    finally:
        value.file.close()
    if len(x) < 32 or not np.isfinite(x).all() or np.any(x < 0) or np.any(x.sum(axis=1) <= 0):
        raise ValueError(f"Invalid nonnegative normalized expression: {path}")
    return x, c, labels


def _size(path):
    value = ad.read_h5ad(path, backed="r")
    try:
        return value.n_obs
    finally:
        value.file.close()


def _save_probe(path, probe):
    scaler, classifier = probe.steps[0][1], probe.steps[1][1]
    _save_npz(
        path, scale=scaler.scale_, mean=scaler.mean_, variance=scaler.var_,
        samples=np.asarray(scaler.n_samples_seen_), coefficients=classifier.coef_,
        intercept=classifier.intercept_, classes=classifier.classes_.astype(str), iterations=classifier.n_iter_,
    )


def _load_probe(path):
    # Numeric estimator state only: loading evaluation artifacts never unpickles code.
    with np.load(path, allow_pickle=False) as state:
        scaler = StandardScaler(with_mean=False)
        scaler.scale_, scaler.mean_, scaler.var_ = state["scale"], state["mean"], state["variance"]
        scaler.n_samples_seen_ = state["samples"].item()
        scaler.n_features_in_ = len(scaler.scale_)
        classifier = LogisticRegression(max_iter=300, n_jobs=-1)
        classifier.coef_, classifier.intercept_ = state["coefficients"], state["intercept"]
        classifier.classes_, classifier.n_iter_ = state["classes"], state["iterations"]
        classifier.n_features_in_ = scaler.n_features_in_
    return make_pipeline(scaler, classifier)


@dataclass
class EvaluationContext:
    output: Path
    protocol: dict
    cohort: dict
    arrays: dict
    probe: object
    panel: object
    receipt: dict


def _panel_score(context, x, c):
    a, p = context.arrays, context.protocol
    dummy = np.full(len(x), "NA")
    if p["task"] == "T1":
        return context.panel.score_task1_v2(
            x, dummy, a["truth_x"], a["labels"], a["reference_x"],
            probe=context.probe, seed=p["metric_seed"],
        )
    return context.panel.score_task2_v2(
        x, c, dummy, a["truth_x"], a["truth_c"], a["labels"], a["reference_x"],
        probe=context.probe, seed=p["metric_seed"],
    )


def _verify(output, expected=None):
    receipt = read_json(output / "PREPARE_COMPLETE.json")
    if expected is not None and receipt != expected:
        raise ValueError("Evaluation preparation receipt changed")
    if receipt["scorer_identity"] != _identity():
        raise ValueError("Evaluation scorer or dependency identity changed")
    for filename, digest in receipt["artifacts"].items():
        if sha(output / filename) != digest:
            raise ValueError(f"Frozen evaluation artifact changed: {filename}")
    for role, record in receipt["inputs"].items():
        if sha(record["path"]) != record["sha256"]:
            raise ValueError(f"Frozen evaluation input changed: {role}")
    return receipt


def load_context(output):
    """Reload the exact persisted cohort and fitted probe, verifying all identities."""
    output = Path(output).resolve()
    receipt = _verify(output)
    protocol, cohort = read_json(output / "EVALUATION_PROTOCOL.json"), read_json(output / "COHORT.json")
    with np.load(output / "cohort.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    _, panel = metric_loader(protocol["task"])
    return EvaluationContext(output, protocol, cohort, arrays, _load_probe(output / "probe.npz"), panel, receipt)


def prepare(protocol, output):
    """Freeze disjoint truth/ceiling rows, an independent reference sample and one probe."""
    p, output = _protocol(protocol), Path(output).resolve()
    if (output / "PREPARE_COMPLETE.json").exists():
        context = load_context(output)
        if context.protocol != p:
            raise ValueError("Protocol differs from the frozen evaluation")
        return context
    output.mkdir(parents=True, exist_ok=True)
    with _lock(output):
        if any(output.iterdir()) and set(x.name for x in output.iterdir()) != {".evaluation-active"}:
            raise FileExistsError("Incomplete/nonempty evaluation directory; use a new output")
        identity = _identity()
        inputs = {k: {"path": p[k], "sha256": sha(p[k])} for k in ("panel", "target", "reference")}
        if inputs["target"]["sha256"] == inputs["reference"]["sha256"]:
            raise ValueError("Reference must be distinct from the target")
        genes = Path(p["panel"]).read_text().splitlines()
        if len(genes) < 2 or len(genes) != len(set(genes)) or any(not g.strip() for g in genes):
            raise ValueError("Invalid fixed panel")
        n, r = p["truth_cells"], p["reference_cells"]
        target_size, reference_size = _size(p["target"]), _size(p["reference"])
        if target_size < 2 * n or reference_size < r:
            raise ValueError("Insufficient rows for explicit truth/ceiling/reference sizes")
        streams = np.random.SeedSequence(p["evaluation_seed"]).spawn(2)
        selected = np.random.default_rng(streams[0]).choice(target_size, 2 * n, replace=False)
        truth, ceiling = np.sort(selected[:n]), np.sort(selected[n:])
        reference = np.sort(np.random.default_rng(streams[1]).choice(reference_size, r, replace=False))
        spatial = p["task"] == "T2"
        tx, tc, labels = _read(p["target"], genes, truth, spatial)
        cx, cc, _ = _read(p["target"], genes, ceiling, spatial)
        rx, rc, _ = _read(p["reference"], genes, reference, spatial)
        if len(np.unique(labels)) < 2:
            raise ValueError("Truth needs at least two annotated celltypes for the frozen probe")
        metrics, panel = metric_loader(p["task"])
        probe = metrics.train_frozen_probe(tx, labels, seed=p["evaluation_seed"])
        arrays = dict(truth_x=tx, truth_c=tc, ceiling_x=cx, ceiling_c=cc,
                      reference_x=rx, reference_c=rc, labels=labels)
        cohort = {
            "genes": genes, "truth_source_rows": truth, "ceiling_source_rows": ceiling,
            "reference_source_rows": reference, "inputs": inputs,
            "target_population_cells": target_size, "reference_population_cells": reference_size,
            "probe_fit": "Frozen once on truth only; never exposed to generation",
            "scope": SCOPE, "sampling": "Uniform cells without replacement; not biological replication",
        }
        context = EvaluationContext(output, p, cohort, arrays, probe, panel, {})
        print(f"Preparing fixed {p['task']} evaluation: {n} truth, {n} ceiling, {r} reference", flush=True)
        floor = _panel_score(context, rx, rc)
        upper = _panel_score(context, cx, cc)
        cohort.update(floor=floor, ceiling=upper)
        write_json(output / "EVALUATION_PROTOCOL.json", p)
        write_json(output / "COHORT.json", cohort)
        _save_npz(output / "cohort.npz", **arrays)
        _save_probe(output / "probe.npz", probe)
        # Inputs changing during preparation invalidate the entire new directory.
        if identity != _identity() or any(sha(v["path"]) != v["sha256"] for v in inputs.values()):
            raise ValueError("Evaluation inputs/scorer changed during preparation")
        receipt = {
            "schema": 1, "scorer_identity": identity, "inputs": inputs,
            "protocol_id": _digest(p),
            "artifacts": {name: sha(output / name) for name in (
                "EVALUATION_PROTOCOL.json", "COHORT.json", "cohort.npz", "probe.npz",
            )},
        }
        write_json(output / "PREPARE_COMPLETE.json", receipt)
        context.cohort, context.receipt = jsonable(cohort), receipt
        return context


def _diagnostics(context, x):
    a = context.arrays
    mean = np.mean(x, axis=0, dtype=np.float64)
    truth = np.mean(a["truth_x"], axis=0, dtype=np.float64)
    reference = np.mean(a["reference_x"], axis=0, dtype=np.float64)
    dp, dt = mean - reference, truth - reference
    norm = float(np.linalg.norm(dp) * np.linalg.norm(dt))
    effect = np.abs(dt) >= 0.25
    probabilities = np.zeros(len(context.probe.classes_), dtype=np.float64)
    for start in range(0, len(x), 256):
        probabilities += context.probe.predict_proba(x[start : start + 256]).sum(axis=0)
    probabilities /= len(x)
    observed = np.asarray([(a["labels"] == label).mean() for label in context.probe.classes_])
    residual = mean - truth
    base_mse = float(np.mean(dt ** 2))
    return {
        "probe_composition_tv": float(0.5 * np.abs(probabilities - observed).sum()),
        "probe_classes": context.probe.classes_.tolist(),
        "predicted_composition": probabilities.tolist(), "truth_composition": observed.tolist(),
        "gene_mean_mae": float(np.abs(residual).mean()),
        "gene_mean_rmse": float(np.sqrt(np.mean(residual ** 2))),
        "gene_mean_rmse_over_no_change": float(np.sqrt(np.mean(residual ** 2) / base_mse))
        if base_mse > 0 else None,
        "mean_log_expression_delta_cosine": float(dp @ dt / norm) if norm > 0 else None,
        "effect_gene_direction_agreement": float(np.mean(np.sign(dp[effect]) == np.sign(dt[effect])))
        if effect.any() else None,
        "effect_gene_count": int(effect.sum()),
        "delta_definition": "difference of mean input log-normalized expression; not log of mean counts",
        "cell_correspondence": "none",
    }


def _paired(a, b, task):
    raw, improvement = {}, {}
    for metric in WEIGHTS[task]:
        av, bv = a.get(metric), b.get(metric)
        valid = av is not None and bv is not None and np.isfinite(av) and np.isfinite(bv)
        raw[metric] = float(av - bv) if valid else None
        improvement[metric] = oriented(metric, av) - oriented(metric, bv) if valid else None
    return {"raw_delta": raw, "oriented_improvement": improvement}


def score_predictions(context, predictions):
    """Append candidates, or reuse a byte-verified result for the same named record."""
    if not isinstance(context, EvaluationContext):
        context = load_context(context)
    output, p = context.output, context.protocol
    records = jsonable(predictions)
    if len({r["name"] for r in records}) != len(records):
        raise ValueError("Duplicate prediction names in evaluation batch")
    with _lock(output):
        _verify(output, context.receipt)
        results = []
        for record in records:
            name = record["name"]
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,150}", name):
                raise ValueError("Prediction name must be a safe unique filename component")
            path = Path(record["path"])
            if not path.is_absolute() or not path.is_file():
                raise ValueError("Prediction path must be an existing absolute file")
            record["path"] = str(path.resolve())
            if not isinstance(record.get("sha256"), str) or sha(path) != record["sha256"]:
                raise ValueError(f"Prediction digest mismatch: {name}")
            result_path = output / "results" / f"{name}.json"
            receipt_path = output / "results" / f"{name}.receipt.json"
            if result_path.exists() or receipt_path.exists():
                if not result_path.exists() or not receipt_path.exists():
                    raise ValueError(f"Incomplete cached prediction result: {name}")
                receipt = read_json(receipt_path)
                result = read_json(result_path)
                if receipt != {"result_sha256": sha(result_path)} or result["prediction"] != record:
                    raise ValueError(f"Changed cached prediction/result: {name}")
                if result["protocol_id"] != context.receipt["protocol_id"]:
                    raise ValueError(f"Cached result belongs to another protocol: {name}")
                results.append(result)
                continue
            print(f"Scoring fixed cohort: {name}", flush=True)
            x, c, _ = _read(path, context.cohort["genes"], None, p["task"] == "T2", prediction=True)
            raw = _panel_score(context, x, c)
            local = local_score(raw, context.cohort["floor"], context.cohort["ceiling"], p["task"])
            published = None
            if p.get("anchors") is not None:
                floor = {m: anchor["floor"] for m, anchor in p["anchors"].items()}
                ceiling = {m: anchor["ceiling"] for m, anchor in p["anchors"].items()}
                published = local_score(raw, floor, ceiling, p["task"])
            result = {
                "prediction": record, "protocol_id": context.receipt["protocol_id"],
                "cohort_sha256": context.receipt["artifacts"]["COHORT.json"],
                "cells": len(x), "raw": raw, "local_formula_score": local["local_formula_score"],
                "local_anchors": local,
                "published_anchor_score": published["local_formula_score"] if published else None,
                "published_anchor_details": published, "diagnostics": _diagnostics(context, x),
                "paired_vs_reference": _paired(raw, context.cohort["floor"], p["task"]),
                "scope": SCOPE,
            }
            if sha(path) != record["sha256"]:
                raise ValueError(f"Prediction changed while being scored: {name}")
            write_json(result_path, result)
            write_json(receipt_path, {"result_sha256": sha(result_path)})
            results.append(jsonable(result))
            del x, c
        by_name = {r["prediction"]["name"]: r for r in results}
        paired = []
        for candidate, control in p.get("paired_controls", []):
            if candidate in by_name and control in by_name:
                paired.append({"candidate": candidate, "control": control,
                               **_paired(by_name[candidate]["raw"], by_name[control]["raw"], p["task"])})
        return {
            "task": p["task"], "protocol_id": context.receipt["protocol_id"], "rows": results,
            "paired_effects": paired, "scope": SCOPE,
            "evaluation_seed": p["evaluation_seed"], "metric_seed": p["metric_seed"],
        }


def evaluate(protocol, output):
    """Prepare/reuse an independent evaluation and score the supplied prediction list."""
    context = prepare(protocol, output)
    return score_predictions(context, protocol.get("predictions", []))
