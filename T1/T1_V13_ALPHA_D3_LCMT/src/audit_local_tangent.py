"""Fixed H2 local-tangent feasibility audit; never a prediction generator.

Main launches AFTER its numerical queue ends: python -B src/audit_local_tangent.py
Importing this module opens no data. Execution uses common.lock/command, frozen
H2 training/code/generation seals, and admitted E8.5/E9.5 source expression.
No fitting, target PCA/scaling/kNN, threshold search, H4 gates or local-model
training/generation occurs. E10.5 is read only after ALL source directions and
controls are frozen, for exact-native-state postseal historical evaluation.

Coordinates are the frozen H2 TRAIN nuisance-residualized selected features /
TRAIN gene_scale (at most 128 per parent). In each eligible exact state, sample
at most 512 E9.5 cells by fixed seed after sorting IDs. Find exactly k=16 nearest
other sampled same-state cells, then retain ONLY strictly higher frozen tanh
maturity scores. Average their ACTUAL selected-gene log-expression differences
per cell, then average over ALL sampled origin cells, including zero vectors
when no upward neighbor exists. There is no fitted step size: use one tangent
step to predict the centroid change. All centroids use all exact-state cells.

Fixed source compatibility: cos(tangent, E9.5_mean-E8.5_mean) > .1.
Fixed measured direction: source compatibility AND future cosine > .1 AND
||tangent-(E10.5_mean-E9.5_mean)||^2 / ||E10.5_mean-E9.5_mean||^2 < .95.
Means and tangents above are actual log-expression on the SAME selected genes.
Controls are -tangent, wrong-parent neighbor differences on recipient genes,
one random equal-norm vector, and one gene permutation. Wrong-parent control
also matches tangent norm; choose the first valid donor in source label order,
never using target availability or scores. Missing/zero controls remain missing.
Report both target-only and source-plus-target passes to avoid making controls
fail solely through the source compatibility gate. No independent biology claim.
"""

import gc
import hashlib
import json
import os
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np
from scipy.spatial.distance import cdist

CAP, K, SEED = 512, 16, 1301
COS_MIN, RELATIVE_MSE_MAX = .1, .95
CONTROLS = ("LOCAL", "WRONG_DIRECTION", "WRONG_LINEAGE", "RANDOM_EQUAL_NORM", "GENE_PERMUTED")


def _rng(label, role):
    token = repr((SEED, "local_tangent", label, role)).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(token).digest()[:8], "little"))


def _cos(a, b):
    norm_a, norm_b = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.clip(np.dot(a / norm_a, b / norm_b), -1, 1)) if min(norm_a, norm_b) > 1e-12 else None


def _centroid(x, rows, features):
    return np.asarray(x[rows][:, features].mean(axis=0), dtype=float).ravel()


def _load_stage(C, M, stage, seal):
    if stage not in (8.5, 9.5, 10.5):
        raise ValueError("Only admitted E8.5/E9.5/E10.5 may enter this audit")
    x, labels, ids, binding = C.core.official(stage)
    if hasattr(C.core.official, "cache_clear"):
        C.core.official.cache_clear()
    labels, ids = np.asarray(labels), np.asarray(ids)
    if (labels.shape != (x.shape[0],) or ids.shape != labels.shape or
            any(not isinstance(label, (str, np.str_)) for label in labels)):
        raise ValueError("Need exact native string labels and aligned official IDs")
    if stage in (8.5, 9.5):
        role = "past" if stage == 8.5 else "origin"
        if (binding.get("sha256") != seal[role].get("sha256") or
                C.digest(ids) != seal[role + "_ids_SHA"]):
            raise ValueError("Official source differs from frozen H2 training identity")
    return M._matrix(x), labels, ids, binding


def local_tangent(raw, coordinates, maturity):
    """Bounded exact kNN; return expression tangent, row weights, graph counts.

    raw has <=512 rows and <=128 columns. Row weights also allow evaluating a
    donor's same source-neighbor differences on a recipient's selected genes.
    """
    n = len(maturity)
    if not K < n <= CAP:
        raise ValueError("Local graph requires 17..512 origin cells")
    distance = cdist(coordinates, coordinates, metric="sqeuclidean")
    np.fill_diagonal(distance, np.inf)
    neighbors = np.argsort(distance, axis=1, kind="stable")[:, :K]
    weights = np.zeros(n, dtype=float)
    n_edges, n_active = 0, 0
    for i, nearest in enumerate(neighbors):
        upward = nearest[maturity[nearest] > maturity[i]]
        if len(upward):
            weights[i] -= 1 / n
            np.add.at(weights, upward, 1 / (n * len(upward)))
            n_active += 1
            n_edges += len(upward)
    tangent = weights @ raw
    return tangent, weights, {"n_sampled": n, "k": K, "n_upward_edges": n_edges,
                              "n_cells_with_upward_neighbor": n_active,
                              "n_cells_with_zero_local_step": n - n_active}


def _source_directions(C, M, model, seal):
    records = {}
    for label, state in sorted(model["states"].items()):
        parent = model["parents"].get(state["parent"])
        features = np.asarray(parent["gene_indices"], dtype=int) if parent else np.array([], dtype=int)
        if parent is not None and not 0 < len(features) <= 128:
            raise ValueError("Expected frozen H2 parent features, at most 128 genes")
        records[label] = {"parent": state["parent"], "features": features,
                          "eligible": bool(state["eligible"]), "n_past": 0, "n_origin": 0,
                          "reason": None if state["eligible"] else state["reason"]}
    bindings = {}
    for stage in (8.5, 9.5):
        x, labels, ids, bindings[str(stage)] = _load_stage(C, M, stage, seal)
        if x.shape[1] != len(model["genes"]):
            raise ValueError("Source panel differs from frozen H2 model")
        for label in np.unique(labels):
            label = str(label)
            if label not in records:
                records[label] = {"eligible": False, "parent": None, "features": np.array([], int),
                                  "n_past": 0, "n_origin": 0, "reason": "unknown_exact_native_source_state"}
            r = records[label]
            rows = np.flatnonzero(labels == label)
            role = "past" if stage == 8.5 else "origin"
            r["n_" + role] = len(rows)
            if not r["eligible"]:
                continue
            r[role + "_mean"] = _centroid(x, rows, r["features"])
            if stage == 8.5:
                continue
            if not r["n_past"]:
                r["reason"] = "no_exact_E8.5_counterpart"
                continue
            if len(rows) <= K:
                r["reason"] = "fewer_than_17_origin_cells_for_fixed_k16"
                continue
            rows = rows[np.argsort(ids[rows].astype(str), kind="stable")]
            if len(rows) > CAP:
                rows = rows[np.sort(_rng(label, "origin_sample").choice(len(rows), CAP, replace=False))]
            block = x[rows].tocsr()
            parent, state = model["parents"][r["parent"]], model["states"][label]
            if label not in parent["allowed_states"]:
                raise ValueError("Inconsistent frozen H2 eligibility")
            nuisance = M._nuisance(block, model["cycle_gene_indices"])
            coordinates = M._transform(parent, block, nuisance)
            scores = np.tanh((coordinates @ parent["weights"] - state["center"]) / state["scale"]).astype("f4")
            raw = block[:, r["features"]].toarray().astype(float)
            tangent, weights, graph = local_tangent(raw, coordinates, scores)
            r.update(tangent=tangent, weights=weights, block=block, graph=graph,
                     sampled_ids_SHA=C.digest(ids[rows].astype(str)),
                     source_delta=r["origin_mean"] - r["past_mean"])
        del x
        gc.collect()
    # All control vectors are constructed here, before any future expression is loaded.
    for label, r in sorted(records.items()):
        if "tangent" not in r:
            r["reason"] = r["reason"] or "no_exact_origin_counterpart"
            continue
        tangent, d = r["tangent"], len(r["features"])
        norm = float(np.linalg.norm(tangent))
        random = _rng(label, "random_equal_norm").normal(size=d)
        random *= norm / max(float(np.linalg.norm(random)), 1e-12)
        r["directions"] = {"LOCAL": tangent, "WRONG_DIRECTION": -tangent,
                           "RANDOM_EQUAL_NORM": random,
                           "GENE_PERMUTED": tangent[_rng(label, "gene_permutation").permutation(d)]}
        donors = [name for name, donor in sorted(records.items())
                  if donor["parent"] != r["parent"] and "tangent" in donor
                  and np.linalg.norm(donor["tangent"]) > 1e-12]
        r["wrong_lineage_donor"] = donors[0] if donors else None
        if donors:
            donor = records[donors[0]]
            wrong = donor["weights"] @ donor["block"][:, r["features"]].toarray()
            if np.linalg.norm(wrong) > 1e-12:
                r["directions"]["WRONG_LINEAGE"] = wrong * (norm / np.linalg.norm(wrong))
    for r in records.values():
        r.pop("block", None)
        r.pop("weights", None)
    gc.collect()
    return records, bindings


def _measure(r, method, future_mean):
    row = {"method": method, "eligible": r["eligible"], "parent": r["parent"],
           "n_features": len(r["features"]), "n_past": r["n_past"], "n_origin": r["n_origin"],
           "n_future": r.get("n_future", 0), "status": "SKIPPED", "reason": r["reason"],
           "source_cosine": None, "target_cosine": None, "target_relative_centroid_MSE": None,
           "source_compatible": False, "target_direction_pass": False, "measured_direction": False,
           "wrong_lineage_donor": r.get("wrong_lineage_donor") if method == "WRONG_LINEAGE" else None}
    vector = r.get("directions", {}).get(method)
    if vector is not None and "source_delta" in r:
        row["tangent_norm"] = float(np.linalg.norm(vector))
        row["source_shift_norm"] = float(np.linalg.norm(r["source_delta"]))
        row["source_cosine"] = _cos(vector, r["source_delta"])
        row["source_compatible"] = row["source_cosine"] is not None and row["source_cosine"] > COS_MIN
    if row["reason"] is None:
        if vector is None:
            row["reason"] = "no_different_parent_source_donor_or_zero_projected_donor_tangent"
        elif np.linalg.norm(vector) <= 1e-12:
            row["reason"] = "zero_tangent_or_no_strictly_higher_maturity_neighbors"
        elif np.linalg.norm(r["source_delta"]) <= 1e-12:
            row["reason"] = "zero_source_past_to_origin_centroid_shift"
        elif future_mean is None:
            row["reason"] = "no_exact_future_native_state_counterpart"
        elif np.linalg.norm(future_mean - r["origin_mean"]) <= 1e-12:
            row["reason"] = "zero_future_centroid_shift_relative_MSE_undefined"
    if row["reason"] is not None:
        return row
    target_delta = future_mean - r["origin_mean"]
    source_cos, target_cos = _cos(vector, r["source_delta"]), _cos(vector, target_delta)
    relative = float(np.square(vector - target_delta).sum() / np.square(target_delta).sum())
    row.update(status="EVALUATED", source_cosine=source_cos, target_cosine=target_cos,
               target_relative_centroid_MSE=relative, tangent_norm=float(np.linalg.norm(vector)),
               source_shift_norm=float(np.linalg.norm(r["source_delta"])),
               future_shift_norm=float(np.linalg.norm(target_delta)))
    row["source_compatible"] = source_cos is not None and source_cos > COS_MIN
    row["target_direction_pass"] = target_cos is not None and target_cos > COS_MIN and relative < RELATIVE_MSE_MAX
    row["measured_direction"] = row["source_compatible"] and row["target_direction_pass"]
    return row


def run():
    import common as C
    import maturity_model as M
    from audit_maturity_confounds import _verify_seals

    C.command()
    csv_path, report_path = (C.ROOT / "evidence" / name for name in
                             ("LOCAL_TANGENT_DIRECTION.csv", "LOCAL_BRANCH_EVIDENCE.json"))
    with C.lock():
        for path in (csv_path, report_path):
            if path.exists():
                raise FileExistsError(path)
        model_path, seal, provenance = _verify_seals(C, True)
        if Path(M.__file__).resolve() != (C.ROOT / "src/maturity_model.py").resolve():
            raise ValueError("Imported maturity implementation is not the frozen H2 source file")
        repair_path = C.ROOT / "experiments/H2/FRONTIER_REPAIR_SEAL.json"
        if repair_path.exists():
            repair = json.loads(repair_path.read_text())
            if repair.get("source_only") is not True or repair.get("target_used_for_repair_cell_selection") is not False:
                raise ValueError("Frontier repair must be sealed source-only")
            provenance[str(repair_path)] = C.sha(repair_path)
            for key in ("packets", "aliases"):
                for name, digest in repair.get(key, {}).items():
                    if Path(name).name != name or C.sha(repair_path.parent / name) != digest:
                        raise ValueError("Frontier repair artifact hash mismatch")
                    provenance[str(repair_path.parent / name)] = digest
        model = C.thaw_tree(model_path)
        if model.get("schema_version") != "lcmt_pairwise_v1" or model["metadata"]["shuffle_stage"]:
            raise ValueError("Require original frozen H2 maturity model")
        np.testing.assert_array_equal(model["genes"], C.core.panel())
        records, bindings = _source_directions(C, M, model, seal)
        source_snapshot = {label: {
            "graph": r.get("graph"), "sampled_ids_SHA": r.get("sampled_ids_SHA"),
            "selected_genes": np.asarray(model["genes"])[r["features"]].tolist(),
            "source_delta": r.get("source_delta"),
            "direction_SHA": {name: C.digest(vector) for name, vector in r.get("directions", {}).items()}}
            for label, r in sorted(records.items())}
        # This line is the first and only future-expression read. Coordinates,
        # neighbors, step sizes, donor selection and controls are already fixed.
        x, labels, ids, future_binding = _load_stage(C, M, 10.5, seal)
        if x.shape[1] != len(model["genes"]):
            raise ValueError("Future panel differs from the frozen source panel")
        future_means = {}
        for label in np.unique(labels):
            label = str(label)
            cells = np.flatnonzero(labels == label)
            if label not in records:
                records[label] = {"eligible": False, "parent": None, "features": np.array([], int),
                                  "n_past": 0, "n_origin": 0, "reason": "new_future_exact_state_no_source_counterpart"}
            records[label]["n_future"] = len(cells)
            if "origin_mean" in records[label]:
                future_means[label] = _centroid(x, cells, records[label]["features"])
        del x, labels, ids
        gc.collect()
        rows = [{"state": label, **_measure(r, method, future_means.get(label))}
                for label, r in sorted(records.items()) for method in CONTROLS]
        summary = {}
        for method in CONTROLS:
            evaluated = [r for r in rows if r["method"] == method and r["status"] == "EVALUATED"]
            summary[method] = {
                "n_evaluated_states": len(evaluated),
                "n_source_compatible": sum(r["source_compatible"] for r in evaluated),
                "n_target_direction_pass": sum(r["target_direction_pass"] for r in evaluated),
                "n_measured_direction": sum(r["measured_direction"] for r in evaluated),
                "mean_target_cosine": float(np.mean([r["target_cosine"] for r in evaluated])) if evaluated else None,
                "mean_target_relative_centroid_MSE": float(np.mean([r["target_relative_centroid_MSE"] for r in evaluated])) if evaluated else None,
            }
        for path, digest in provenance.items():
            if C.sha(path) != digest:
                raise ValueError("Sealed input changed during local audit: " + path)
        C.table(csv_path, rows)
        C.save(report_path, dict(
            created=C.now(), status="FEASIBILITY_ONLY_EVALUATED", evidence_class="POSTSEAL_HISTORICAL_DEV",
            code_SHA=C.sha(Path(__file__)), input_SHA=provenance, source_bindings=bindings,
            future_binding=future_binding, csv_path=csv_path, csv_SHA=C.sha(csv_path),
            fixed_method=dict(seed=SEED, max_origin_cells_per_state=CAP, k=K,
                coordinates="Frozen H2 TRAIN residualizer and gene scales; at most 128 selected features",
                tangent="Mean actual neighbor expression difference; equal origin weight including zero steps",
                centroid="All cells with exact native label; source-trained selected gene coordinates only",
                step_size=1.0, source_cosine_strictly_greater_than=COS_MIN,
                target_cosine_strictly_greater_than=COS_MIN, target_relative_centroid_MSE_strictly_less_than=RELATIVE_MSE_MAX,
                measured_direction="Source-compatible AND both target thresholds; no threshold search",
                relative_MSE="Squared error after one tangent step / squared error of unchanged origin centroid",
                controls=list(CONTROLS[1:]), wrong_lineage="First source-valid different-parent label; donor neighbor differences on recipient genes; equal norm"),
            all_directions_frozen_before_future_read=True, source_direction_snapshot=source_snapshot,
            summary=summary, source_file_stage_confounded=True, independent_biological_replication=False,
            limitations=["H2 accepted states/features already selected using technical source DEV",
                         "Origin cells include H2 TRAIN and DEV; no new independent holdout",
                         "Actual log-expression differences on selected genes only; no full-panel feasibility claim",
                         "Future exact-label missingness and zero shifts/tangents are explicit skipped rows",
                         "One fixed realization per random/permutation control; no null-distribution significance claim"],
            maturity_refitted=False, target_coordinate_fit=False, target_neighbor_search=False,
            target_feedback_to_predictor=False, H4_state_gates_learned=False,
            LCMT_LOCAL_training_done=False, LCMT_LOCAL_generation_done=False,
            dense_full_panel_update=False, hidden_E12_5_reads=0, official_calls=0))
    print("LOCAL_TANGENT_AUDIT_COMPLETE", report_path, flush=True)
    return report_path


if __name__ == "__main__":
    run()
