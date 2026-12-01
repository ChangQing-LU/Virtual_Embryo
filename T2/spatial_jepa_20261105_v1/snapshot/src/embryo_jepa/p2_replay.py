"""P2 replay with pinned inputs and explicit historical-receipt acceptance.

The public index supplies counts and anchors, not cell identities. Consequently
the seeded reconstruction is labelled unverified. Matching counts is never used
as evidence of reproducing the scoring server's cohort.
"""

from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re

import anndata as ad
import numpy as np
from scipy import sparse

from .artifacts import ROOT, jsonable, read_json, sha, write_json
from .evaluation import metric_loader
from .p2_scoring import WEIGHTS, score
from .release_evaluation import _lock, _save_npz


BOARD_FILES = {
    "T1:val": ("p3_20261028/T1/E10.5_RNA.h5ad", "E9.5_RNA.h5ad"),
    "T2:embryo:val_interp": ("p3_20261028/T2/E7.5.h5ad", "E7.25.h5ad"),
    "T2:heart:val_interp": ("p3_20261028/T2/E8.5.h5ad", "E8.25_late.h5ad"),
    "T2:heart:val_extrap": ("p3_20261028/T2/E10.5.h5ad", "E9.5.h5ad"),
    "T3:gata4": ("p3_20261028/T3/E8.75_gata4_ko_2.h5ad", "E8.75.h5ad"),
}
# KO2 alone agrees with the published 2320 truth cells. This is count-based
# evidence, not an attestation of the server loader's replicate selection.
REPLICATE_FILES = {"T3:gata4": "p3_20261028/T3/E8.75_gata4_ko_1.h5ad"}
PUBLIC_SCORER_COMMIT = "46d41e63f42a9aab815db20b742feeccd249cb17"
SCOPE = "Offline P2 replay; official equivalence requires protocol evidence and receipt acceptance."


def digest(value):
    return hashlib.sha256(json.dumps(jsonable(value), sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def identity():
    paths = sorted((ROOT / "src/embryo_jepa/_vendor/veckit").rglob("*.py"))
    paths += [Path(__file__), ROOT / "src/embryo_jepa/p2_scoring.py",
              ROOT / "src/embryo_jepa/evaluation.py", ROOT / "src/embryo_jepa/release_evaluation.py",
              ROOT / "src/embryo_jepa/artifacts.py", ROOT / "scripts/p2_replay.py"]
    return {"code": {str(p.relative_to(ROOT)): sha(p) for p in paths},
            "versions": {p: importlib.metadata.version(p)
                         for p in ("numpy", "scipy", "anndata", "h5py", "pandas", "scikit-learn")},
            "public_scorer_commit": PUBLIC_SCORER_COMMIT}


def _rows(values, population, name):
    a = np.asarray(values)
    if a.ndim != 1 or a.dtype.kind not in "iu" or len(a) == 0:
        raise ValueError(f"{name}: nonempty integer row indices required")
    if len(np.unique(a)) != len(a) or np.any(a < 0) or np.any(a >= population):
        raise ValueError(f"{name}: duplicate or out-of-range rows")
    return a.astype(np.int64)


def select_rows(target_size, reference_size, board, sampling, explicit=None):
    """Preserve selected order: seeded metric subsamples depend on row order."""
    if sampling["mode"] == "explicit_rows":
        if explicit is None:
            raise ValueError("Explicit cohort manifest required")
        truth = _rows(explicit["truth_source_rows"], target_size, "truth")
        ceiling = _rows(explicit["ceiling_source_rows"], target_size, "ceiling")
        reference = _rows(explicit["reference_source_rows"], reference_size, "reference")
    elif sampling["mode"] == "index_counts_seeded":
        seed = sampling["seed"]
        if any(type(sampling[k]) is not int or sampling[k] < 0 for k in ("seed", "split_seed")):
            raise ValueError("Nonnegative integer sampling/split seed required")
        # A declared reconstruction, NOT an assertion about the official loader.
        # Odd 10% cohorts retain their extra cell in the ceiling half.
        n = round(target_size * 0.1)
        if n // 2 != board["truth_cells"] or round(reference_size * 0.1) != board["ref_cells"]:
            raise ValueError("Released populations do not agree with the public 10% counts")
        selected = np.random.default_rng(seed).choice(target_size, n, replace=False)
        # Match the published split_half primitive; its deployment and seed
        # on the P2 server are still unverified.
        halves = np.random.default_rng(sampling["split_seed"]).permutation(n)
        truth, ceiling = selected[halves[:n // 2]], selected[halves[n // 2:]]
        reference = np.random.default_rng(seed).choice(reference_size, board["ref_cells"], replace=False)
    else:
        raise ValueError("Unknown sampling mode")
    if len(truth) != board["truth_cells"] or len(reference) != board["ref_cells"]:
        raise ValueError("Cohort counts differ from official index")
    if len(ceiling) not in (len(truth), len(truth) + 1) or np.intersect1d(truth, ceiling).size:
        raise ValueError("Ceiling must be a disjoint second half of the target cohort")
    return truth, ceiling, reference


def read_matrix(path, genes, rows=None, spatial=False, prediction=False, limits=None):
    """Read log-normalized .X unchanged; retain file/cohort order and float32."""
    a = ad.read_h5ad(path, backed="r")
    try:
        if not a.var_names.is_unique or set(genes) - set(a.var_names):
            raise ValueError("Missing or duplicate panel genes")
        if prediction:
            if a.var_names.tolist() != genes or "celltype" in a.obs:
                raise ValueError("Prediction requires exact panel order and no celltype labels")
            if limits and not limits[0] <= a.n_obs <= limits[1]:
                raise ValueError("Prediction cell count outside official board limits")
        rows = np.arange(a.n_obs) if rows is None else _rows(rows, a.n_obs, "read")
        columns = a.var_names.get_indexer(genes)
        x = np.empty((len(rows), len(genes)), dtype=np.float32)
        for start in range(0, len(rows), 128):
            selected = rows[start:start + 128]
            order = np.argsort(selected)
            block = a.X[selected[order], :][:, columns]
            block = block.toarray() if sparse.issparse(block) else np.asarray(block)
            x[start:start + len(selected)] = block[np.argsort(order)]
        c = np.empty((0, 3), dtype=np.float32)
        if spatial:
            if "spatial_3D" not in a.obsm:
                raise ValueError("Missing spatial_3D")
            c = np.asarray(a.obsm["spatial_3D"][rows], dtype=np.float32)
            if c.ndim != 2 or c.shape[0] != len(x) or c.shape[1] < 3:
                raise ValueError("Invalid spatial_3D shape")
            c = c[:, :3]
        names = np.asarray(a.obs_names[rows], dtype=str)
    finally:
        a.file.close()
    if not np.isfinite(x).all() or np.any(x < 0) or not np.isfinite(c).all():
        raise ValueError("Expression/coordinates must be finite; expression must be nonnegative")
    return x, c, names


def primary_metrics(task, pred_x, pred_c, true_x, true_c, ref_x, seed):
    """Official ranking functions and v2 rounding, excluding unranked diagnostics.

    No probe is needed by any ranked T1/T2/T3 metric. In public T2 metrics_v2,
    neighborhood_mmd uses its own default seed; deliberately preserve that call.
    """
    if task not in WEIGHTS:
        raise ValueError("Unsupported P2 task")
    metrics, panel = metric_loader(task)
    de = panel.de_score(pred_x, true_x, ref_x)
    raw = {"de_score": round(de["score"], 4) if np.isfinite(de["score"]) else None,
           "de_direction": round(panel.de_direction(pred_x, true_x, ref_x), 4),
           "mmd_u": round(panel.mmd_unbiased(pred_x, true_x, seed=seed), 5),
           "variogram": round(panel.variogram_score(pred_x, true_x, seed=seed), 6)}
    if task == "T2":
        dice, _ = panel.occupancy_dice(pred_c, true_c, seed=seed)
        raw.update(d2_shape=round(panel.d2_distance(pred_c, true_c, seed=seed), 5),
                   occupancy_dice=round(dice, 4),
                   scale_log_ratio=round(panel.scale_log_ratio(pred_c, true_c), 4),
                   neighborhood_mmd=round(metrics.neighborhood_mmd(pred_x, pred_c, true_x, true_c), 5))
    elif task == "T3":
        slope, _ = panel.severity_slope(pred_x, true_x, ref_x)
        raw["severity_slope"] = round(slope, 4) if np.isfinite(slope) else None
    return jsonable(raw)


@dataclass
class ReplayContext:
    output: Path
    protocol: dict
    cohort: dict
    arrays: dict
    receipt: dict


def _verify(output):
    receipt = read_json(output / "PREPARE_COMPLETE.json")
    if identity() != receipt["identity"]:
        raise ValueError("Replay code or numerical environment changed; use a new run")
    for name, expected in receipt["artifacts"].items():
        if sha(output / name) != expected:
            raise ValueError(f"Frozen artifact changed: {name}")
    if digest(read_json(output / "PROTOCOL.json")) != receipt["protocol_id"]:
        raise ValueError("Preparation protocol ID disagrees with frozen protocol")
    for role, info in receipt["inputs"].items():
        if sha(info["path"]) != info["sha256"]:
            raise ValueError(f"Frozen input changed: {role}")
    return receipt


def load_context(output):
    output = Path(output).resolve()
    receipt = _verify(output)
    with np.load(output / "cohort.npz", allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    return ReplayContext(output, read_json(output / "PROTOCOL.json"),
                         read_json(output / "COHORT.json"), arrays, receipt)


def prepare(config, data_root, output):
    config = jsonable(config)
    output, root = Path(output).resolve(), Path(data_root).resolve()
    if config["board"] not in BOARD_FILES:
        raise ValueError("Only the released T1/T2/T3 P2 boards are supported")
    if type(config["metric_seed"]) is not int or config["metric_seed"] < 0:
        raise ValueError("Explicit nonnegative metric_seed required")
    if (output / "PREPARE_COMPLETE.json").exists():
        context = load_context(output)
        if context.protocol["config"] != config or context.protocol["data_root"] != str(root):
            raise ValueError("Configuration differs from frozen replay")
        return context
    output.mkdir(parents=True, exist_ok=True)
    with _lock(output):
        if set(p.name for p in output.iterdir()) != {".evaluation-active"}:
            raise FileExistsError("Nonempty/incomplete replay directory; use a new run")
        frozen_identity = identity()
        index_path = root / "index.json"
        board = read_json(index_path)[config["board"]]
        target, reference = [root / p for p in BOARD_FILES[config["board"]]]
        paths = dict(index=index_path, panel=root / board["genes_file"], target=target, reference=reference)
        if config["board"] in REPLICATE_FILES:
            paths["replicate"] = root / REPLICATE_FILES[config["board"]]
        explicit = None
        if config["sampling"]["mode"] == "explicit_rows":
            paths["cohort_manifest"] = Path(config["sampling"]["manifest"]).resolve()
            explicit = read_json(paths["cohort_manifest"])
        inputs = {k: {"path": str(p), "sha256": sha(p)} for k, p in paths.items()}
        genes = paths["panel"].read_text().splitlines()
        gene_digest = hashlib.sha256("\n".join(genes).encode()).hexdigest()
        if (len(genes) != board["n_genes"] or len(set(genes)) != len(genes)
                or gene_digest[:16] != board["genes_sha256"]):
            raise ValueError("Panel disagrees with public index")
        sizes = []
        for p in (target, reference):
            a = ad.read_h5ad(p, backed="r")
            sizes.append(a.n_obs)
            a.file.close()
        if explicit is not None:
            if (explicit.get("board") != config["board"]
                    or any(explicit.get(k + "_sha256") != inputs[k]["sha256"]
                           for k in ("target", "reference"))):
                raise ValueError("Explicit row manifest must bind board and source file SHA256")
        truth, ceiling, ref = select_rows(*sizes, board, config["sampling"], explicit)
        spatial = board["needs_coords"]
        tx, tc, tn = read_matrix(target, genes, truth, spatial)
        cx, cc, cn = read_matrix(target, genes, ceiling, spatial)
        rx, rc, rn = read_matrix(reference, genes, ref, spatial)
        # Seed 0 is the public offline scorer default, NOT proof of the server seed.
        gaps = ["P2 server scorer version and dependency versions are not attested",
                "P2 server metric seed is not attested"]
        if explicit is None:
            gaps.append("Official sampled cell identities, order and split seed are unavailable locally")
        else:
            gaps.append("Explicit row manifest supplied; official origin still requires independent verification")
        protocol = {"schema": 1, "config": config, "data_root": str(root), "board": board,
                    "preprocessing": "Released log-normalized X unchanged; ordered panel; float32 X/coordinates",
                    "metric_scope": "Ranked T1/T2/T3 metrics only; no unranked probe or T3 shape diagnostics",
                    "unresolved_protocol_evidence": gaps, "scope": SCOPE}
        cohort = {"truth_source_rows": truth, "ceiling_source_rows": ceiling, "reference_source_rows": ref,
                  "truth_obs_names": tn, "ceiling_obs_names": cn, "reference_obs_names": rn,
                  "target_population_cells": sizes[0], "reference_population_cells": sizes[1], "genes": genes}
        arrays = dict(truth_x=tx, truth_c=tc, ceiling_x=cx, ceiling_c=cc, reference_x=rx, reference_c=rc)
        if "replicate" in paths:
            a = ad.read_h5ad(paths["replicate"], backed="r")
            replicate_size = a.n_obs
            a.file.close()
            replicate_board = {**board, "truth_cells": round(replicate_size * 0.1) // 2}
            replicate_explicit = None
            if explicit is not None:
                if explicit.get("replicate_sha256") != inputs["replicate"]["sha256"]:
                    raise ValueError("Explicit T3 manifest must bind the second replicate SHA256")
                replicate_explicit = {
                    "truth_source_rows": explicit["replicate_truth_source_rows"],
                    "ceiling_source_rows": explicit["replicate_ceiling_source_rows"],
                    "reference_source_rows": ref,
                }
            rt, rc_rows, _ = select_rows(replicate_size, sizes[1], replicate_board,
                                         config["sampling"], replicate_explicit)
            rtx, rtc, rtn = read_matrix(paths["replicate"], genes, rt, spatial)
            rcx, rcc, rcn = read_matrix(paths["replicate"], genes, rc_rows, spatial)
            arrays.update(replicate_truth_x=rtx, replicate_truth_c=rtc,
                          replicate_ceiling_x=rcx, replicate_ceiling_c=rcc)
            cohort["replicate_diagnostic"] = {
                "source": inputs["replicate"], "population_cells": replicate_size,
                "truth_source_rows": rt, "ceiling_source_rows": rc_rows,
                "truth_obs_names": rtn, "ceiling_obs_names": rcn,
                "reference": "Same frozen E8.75 WT cohort as the primary replay; never pool KO replicates",
            }
            protocol["replicate_diagnostic"] = {
                "target": "Gata4 KO1", "main_target": "Gata4 KO2",
                "count_source": "Local 10%/half reconstruction, not independently published KO1 counts",
                "calibration": "Primary T3:gata4 anchors reused only for a local sensitivity comparison",
                "official_replicate_score_available": False,
            }
            gaps.append("T3 ranking replicate KO2 is inferred from published cell count, not server attestation")
        write_json(output / "PROTOCOL.json", protocol)
        write_json(output / "COHORT.json", cohort)
        _save_npz(output / "cohort.npz", **arrays)
        if identity() != frozen_identity or any(sha(v["path"]) != v["sha256"] for v in inputs.values()):
            raise ValueError("Inputs/code changed during preparation")
        receipt = {"schema": 1, "identity": frozen_identity, "inputs": inputs, "protocol_id": digest(protocol),
                   "artifacts": {name: sha(output / name) for name in ("PROTOCOL.json", "COHORT.json", "cohort.npz")}}
        write_json(output / "PREPARE_COMPLETE.json", receipt)
        print(f"Prepared {config['board']}: truth={len(truth)}, ceiling={len(ceiling)}, ref={len(ref)}", flush=True)
        return ReplayContext(output, protocol, jsonable(cohort), arrays, receipt)


def score_prediction(context, record):
    if not isinstance(context, ReplayContext):
        context = load_context(context)
    record = dict(record)
    name = record["name"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,150}", name):
        raise ValueError("Unsafe prediction name")
    path = Path(record["path"]).resolve()
    record["path"] = str(path)
    if sha(path) != record["sha256"]:
        raise ValueError("Prediction SHA256 mismatch")
    with _lock(context.output):
        if _verify(context.output) != context.receipt:
            raise ValueError("Preparation receipt changed")
        result_path = context.output / "results" / f"{name}.json"
        seal = result_path.with_suffix(".receipt.json")
        if result_path.exists() or seal.exists():
            result = read_json(result_path)
            if (read_json(seal) != {"sha256": sha(result_path)} or result["prediction"] != record
                    or result["protocol_id"] != context.receipt["protocol_id"]):
                raise ValueError("Cached result/identity changed")
            return result
        board, a = context.protocol["board"], context.arrays
        x, c, _ = read_matrix(path, context.cohort["genes"], spatial=board["needs_coords"],
                              prediction=True, limits=(board["min_cells"], board["max_cells"]))
        print(f"Scoring {board['key']}: {name}", flush=True)
        raw = primary_metrics(board["task"], x, c, a["truth_x"], a["truth_c"], a["reference_x"],
                              context.protocol["config"]["metric_seed"])
        result = {"prediction": record, "board": board["key"], "protocol_id": context.receipt["protocol_id"],
                  "raw_metrics": raw, "published_anchor_score": score(raw, board["anchors"], board["task"]),
                  "scope": SCOPE}
        if "replicate_truth_x" in a:
            replicate_raw = primary_metrics(board["task"], x, c, a["replicate_truth_x"],
                                             a["replicate_truth_c"], a["reference_x"],
                                             context.protocol["config"]["metric_seed"])
            replicate_score = score(replicate_raw, board["anchors"], board["task"])
            result["replicate_diagnostic"] = {
                "raw_metrics": replicate_raw, "published_primary_anchor_score": replicate_score,
                "score_delta_vs_primary": replicate_score["score"] - result["published_anchor_score"]["score"],
                "scope": "KO1 separately scored with KO2 public anchors; local sensitivity, not official replicate score",
            }
        if sha(path) != record["sha256"]:
            raise ValueError("Prediction changed during scoring")
        write_json(result_path, result)
        write_json(seal, {"sha256": sha(result_path)})
        return result


def compare(result, official, tolerance=0.00015):
    """Compare official skill percentages, not mislabelled raw values.

    Tolerance covers 4-decimal displayed skill/headline rounding only. It is not
    a statistical tolerance and must not be enlarged to accept cohort drift.
    """
    if not np.isfinite(tolerance) or not 0 <= tolerance <= 0.00015:
        raise ValueError("Receipt tolerance must not exceed fixed display-rounding allowance 0.00015")
    if result["prediction"]["sha256"] != official["prediction"]["sha256"]:
        raise ValueError("Receipt and replay refer to different prediction bytes")
    if result["board"] != official["board"]:
        raise ValueError("Receipt board mismatch")
    scored = result["published_anchor_score"]
    expected = official["official_skills"]
    metrics = {}
    for metric in WEIGHTS[result["board"].split(":")[0]]:
        target = expected.get(metric)
        actual = 100 * scored["skills"][metric]
        delta = actual - target if target is not None else None
        metrics[metric] = {"official_skill_percent": target, "replay_skill_percent": actual,
                           "delta": delta, "pass": delta is not None and abs(delta) <= tolerance}
    raw_comparison = {}
    if official.get("official_raw_metrics") is not None:
        for metric in WEIGHTS[result["board"].split(":")[0]]:
            actual, target = result["raw_metrics"].get(metric), official["official_raw_metrics"].get(metric)
            delta = actual - target if actual is not None and target is not None else None
            raw_comparison[metric] = {"official": target, "replay": actual, "delta": delta,
                                      "pass": delta is not None and abs(delta) <= 1e-9}
    delta = scored["score"] - official["official_score"]
    return {"name": result["prediction"]["name"], "board": result["board"],
            "official_score": official["official_score"], "replay_score": scored["score"], "score_delta": delta,
            "metrics": metrics, "tolerance": tolerance,
            "pass": (abs(delta) <= tolerance and all(v["pass"] for v in metrics.values())
                     and all(v["pass"] for v in raw_comparison.values())),
            "raw_metrics": raw_comparison,
            "official_raw_metrics_available": official.get("official_raw_metrics") is not None}
