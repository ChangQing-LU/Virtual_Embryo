"""Read-only H2 maturity audit, launched by main after fitting/generation.

Run with the existing interpreter and -B, under the V13 single-worker lock::

    python -B src/audit_maturity_confounds.py --metadata-only
    python -B src/audit_maturity_confounds.py

The default invocation requires H2 GENERATION_COMPLETE and the training seal
before opening admitted E10.5. It scores the frozen E8.5->E9.5 H2 model on
E9.5 and E10.5 ONLY for postseal historical evaluation. It never fits, changes
gates, generates predictions, or sends evaluation results into a predictor.
Only this evaluator calls the future-stage loader. Importing it opens no data.
Completed forward comparisons also produce evidence/MATURITY_FORWARD_DIRECTION.csv
with flat eligible/state/future_minus_origin_mean/AUC/standardized_shift fields.
No CSV is produced in metadata-only mode or without evaluable state pairs.

The forward check uses at most 512 deterministic sampled cells per eligible
exact native state per stage, with at least eight cells in both stages. This
is a fixed lightweight diagnostic, not biological replication, calibration,
an independent source contrast, or a parameter-selection procedure. Missing,
unknown and rejected exact labels are explicitly skipped; no parent matching,
aliasing, fuzzy label matching, or inferred state assignments are allowed.

DEV nuisance correlations stored by the fitter/scorer are PEARSON. Actual
SPEARMAN correlations are recomputed on the audit scoring sample using the
same frozen nuisance definitions; a Pearson coefficient is never relabeled.
Undefined correlations/effects are null with a reason, not fabricated zeros.
"""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path

# Set these before importing numerical libraries; do not start a worker here.
for _thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                         "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_variable] = "1"

import numpy as np
from scipy import stats


MAX_CELLS_PER_STATE = 512
MIN_CELLS_PER_STATE = 8
SAMPLE_SEED = 1301


def _mean(values):
    values = [float(x) for x in values if x is not None and np.isfinite(x)]
    return float(np.mean(values)) if values else None


def _metric(value=None, reason=None):
    return {"value": None if value is None else float(value), "reason": reason}


def metadata_audit(model, scoring_diag=None):
    """Summarize the recursively thawed model without expression access."""
    if model.get("schema_version") != "lcmt_pairwise_v1":
        raise ValueError("Expected H2 lcmt_pairwise_v1 model")
    if model.get("metadata", {}).get("shuffle_stage") is not False:
        raise ValueError("The forward audit requires the original unshuffled H2 model")
    states = []
    fields = ("parent", "eligible", "reason", "n_past", "n_origin",
              "n_train_past", "n_train_origin", "n_dev_past", "n_dev_origin",
              "dev_auc", "dev_reversed_score_auc", "dev_wrong_stage_auc",
              "dev_standardized_effect", "dev_one_sided_p", "dev_q",
              "dev_disjoint_pairs", "dev_pair_win_rate", "dev_pair_win_lower95",
              "train_stage_gap")
    for label, state in sorted(model["states"].items()):
        record = {"exact_native_state": label}
        record.update({key: state.get(key) for key in fields})
        record["dev_auc_missing_reason"] = (None if "dev_auc" in state else
                                             state.get("reason", "no_DEV_evidence"))
        record["DEV_pearson_nuisance_correlations"] = {
            group: state.get("dev_nuisance_correlations_" + group)
            for group in ("past", "origin", "pooled")}
        record["pearson_caveat"] = (
            "Fitter emits 0 for constant/near-constant nuisance; stored zero need not mean independence")
        if scoring_diag is not None:
            d = scoring_diag.get("states", {}).get(label)
            record["original_origin_scoring_diagnostic"] = d
        states.append(record)
    measured = [s for s in states if s["dev_auc"] is not None]
    accepted = [s for s in measured if s["eligible"]]
    parents = {}
    for name, parent in sorted(model["parents"].items()):
        k, q = len(parent["gene_indices"]), len(parent["nuisance_indices"])
        expected = {"weights": (k,), "gene_scale": (k,),
                    "nuisance_center": (q,), "nuisance_scale": (q,),
                    "nuisance_beta": (q, k)}
        for field, shape in expected.items():
            array = np.asarray(parent[field])
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"Invalid thawed parent array: {name}/{field}")
        parents[name] = {"n_features": k, "n_active_nuisances": q,
                         "allowed_states": np.asarray(parent["allowed_states"]).tolist(),
                         "metadata": parent["metadata"]}
    return {
        "schema_version": model["schema_version"], "n_genes": len(model["genes"]),
        "model_metadata": model["metadata"], "parents": parents, "states": states,
        "summary": {
            "n_exact_native_states": len(states), "n_states_with_DEV_auc": len(measured),
            "n_eligible_states_with_DEV_auc": len(accepted),
            "mean_DEV_auc_all_measured_states": _mean(s["dev_auc"] for s in measured),
            "mean_DEV_auc_accepted_states": _mean(s["dev_auc"] for s in accepted),
            "accepted_state_summary_is_gate_selected": True,
        },
        "age_file_identifiability": {
            "age_stages": [8.5, 9.5], "one_file_per_stage": True,
            "age_equals_source_file_indicator": True,
            "independent_stage_and_file_effects_identifiable": False,
            "independent_biological_sample_identities": "UNKNOWN",
            "DEV_auc_also_measures_file_discrimination": True,
            "conclusion": "Held-cell DEV cannot distinguish age direction from source/file effects",
        },
        "source_label_permutation_control": {
            "status": "NOT_DUPLICATED_EQUIVALENT_TO_EXISTING_SHUFFLED_STAGE_MODEL",
            "independent_control": False,
            "reason": "Permuting file/source indicators within exact states is the same null as "
                      "permuting stage assignments because source==stage; retain identical seed "
                      "and full refit semantics to obtain an identical control",
        },
        "existing_controls_not_refit_or_rescored": [
            "SHUFFLED_STAGE_MODEL", "REVERSED_MATURITY", "RANDOM_RANK", "EXPRESSION_ABUNDANCE"],
    }


def _spearman(scores, nuisance, names, cycle_indices):
    result = {}
    for j, name in enumerate(names):
        values = nuisance[:, j]
        if name in ("s_phase_mean", "g2m_phase_mean"):
            module = "s_phase" if name == "s_phase_mean" else "g2m_phase"
            if len(cycle_indices[module]) == 0:
                result[name] = _metric(reason="no_exact_cycle_markers_in_fitted_panel")
                continue
        if len(scores) < 2:
            result[name] = _metric(reason="fewer_than_two_cells")
        elif np.ptp(scores) == 0:
            result[name] = _metric(reason="constant_maturity_score")
        elif np.ptp(values) == 0 or (name == "log_cp10k_mass" and np.std(values) < 1e-3):
            result[name] = _metric(reason="constant_or_roundoff_only_nuisance")
        else:
            rho = float(stats.spearmanr(scores, values).statistic)
            result[name] = (_metric(rho) if np.isfinite(rho) else
                            _metric(reason="undefined_rank_correlation"))
    return result


def compare_states(model, origin, future):
    """Compare ephemeral per-state scoring results, returning aggregate data only.

    Each stage dict maps an exact label to n_total, scores, nuisance_spearman,
    and scoring_diagnostic. Rejected/unknown labels need only n_total. AUC is
    P(score_E10.5 > score_E9.5) + 0.5 * ties, with null .5; 2*AUC-1 has null 0.
    Standardized shift uses E9.5 audit score SD (ddof=1), without refitting.
    """
    rows = []
    for label in sorted(set(model["states"]) | set(origin) | set(future)):
        state = model["states"].get(label)
        a, b = origin.get(label, {}), future.get(label, {})
        row = {"exact_native_state": label, "n_origin_total": a.get("n_total", 0),
               "n_future_total": b.get("n_total", 0), "status": "SKIPPED"}
        if state is None:
            reason = "unknown_exact_native_state_no_alias_or_parent_substitution"
        elif not state.get("eligible"):
            reason = "frozen_H2_state_ineligible: " + state.get("reason", "unknown")
        elif not a.get("n_total") or not b.get("n_total"):
            reason = "no_exact_native_state_match_between_E9.5_and_E10.5"
        elif min(a.get("n_used", 0), b.get("n_used", 0)) < MIN_CELLS_PER_STATE:
            reason = "fewer_than_eight_scored_cells_in_one_or_both_stages"
        else:
            reason = None
        row["skip_reason"] = reason
        if reason is not None:
            rows.append(row)
            continue
        x, y = np.asarray(a["scores"], float), np.asarray(b["scores"], float)
        auc = float(stats.mannwhitneyu(y, x, alternative="two-sided",
                                      method="asymptotic").statistic / (len(x) * len(y)))
        delta = float(y.mean() - x.mean())
        sd = float(x.std(ddof=1))
        standardized = (_metric(delta / sd) if sd > 1e-8 else
                        _metric(reason="origin_score_SD_zero_or_near_zero"))
        row.update({
            "status": "EVALUATED", "n_origin_used": len(x), "n_future_used": len(y),
            "origin_score_mean": float(x.mean()), "future_score_mean": float(y.mean()),
            "origin_score_sd": sd, "score_mean_shift_future_minus_origin": delta,
            "standardized_shift_in_origin_SD": standardized, "AUC_future_gt_origin": auc,
            "AUC_null": .5, "centered_AUC_2auc_minus_1": 2 * auc - 1,
            "shift_positive": delta > 0, "AUC_above_null": auc > .5,
            "origin_saturated_score_fraction": float(np.mean(np.abs(x) >= .999)),
            "future_saturated_score_fraction": float(np.mean(np.abs(y) >= .999)),
            "maturity_vs_nuisance_spearman": {
                "origin": a["nuisance_spearman"], "future": b["nuisance_spearman"]},
            "scoring_diagnostic_PEARSON": {
                "origin": a["scoring_diagnostic"], "future": b["scoring_diagnostic"]},
            "sample_ID_SHA": {"origin": a["sample_ID_SHA"], "future": b["sample_ID_SHA"]},
        })
        rows.append(row)
    evaluated = [r for r in rows if r["status"] == "EVALUATED"]
    n = len(evaluated)
    effects = [r["standardized_shift_in_origin_SD"]["value"] for r in evaluated]
    nuisance_summary = {}
    for stage in ("origin", "future"):
        nuisance_summary[stage] = {
            name: {"mean_abs_state_spearman": _mean(
                abs(r["maturity_vs_nuisance_spearman"][stage][name]["value"])
                if r["maturity_vs_nuisance_spearman"][stage][name]["value"] is not None else None
                for r in evaluated),
                   "n_defined_states": sum(
                r["maturity_vs_nuisance_spearman"][stage][name]["value"] is not None
                for r in evaluated)}
            for name in model["nuisance_names"]}
    return {"states": rows, "summary": {
        "status": "EVALUATED" if n else "NO_EVALUABLE_EXACT_NATIVE_STATE_PAIRS",
        "n_evaluated_states": n, "n_skipped_states": len(rows) - n,
        "aggregation": "Equal state weight; denominators exclude skipped/undefined states",
        "mean_standardized_shift_in_origin_SD": _mean(effects),
        "n_defined_standardized_shifts": sum(x is not None for x in effects),
        "mean_AUC_future_gt_origin": _mean(r["AUC_future_gt_origin"] for r in evaluated),
        "mean_centered_AUC_2auc_minus_1": _mean(r["centered_AUC_2auc_minus_1"] for r in evaluated),
        "percent_states_positive_mean_shift": 100 * sum(r["shift_positive"] for r in evaluated) / n if n else None,
        "percent_states_AUC_above_half": 100 * sum(r["AUC_above_null"] for r in evaluated) / n if n else None,
        "nuisance_spearman": nuisance_summary,
        "no_evaluable_states_is_not_zero_or_positive_direction_evidence": True,
        "no_biological_replicate_p_values_or_generalization_claim": True,
    }}


def _read_json(path):
    return json.loads(Path(path).read_text())


def _forward_csv_rows(model, forward_check):
    """Flatten actual comparisons; skipped states cannot satisfy the local gate."""
    rows = []
    for state in forward_check["states"]:
        label = state["exact_native_state"]
        model_eligible = bool(model["states"].get(label, {}).get("eligible", False))
        evaluated = state["status"] == "EVALUATED"
        rows.append({
            "eligible": model_eligible and evaluated,
            "state": label,
            "future_minus_origin_mean": state.get("score_mean_shift_future_minus_origin"),
            "AUC": state.get("AUC_future_gt_origin"),
            "standardized_shift": state.get("standardized_shift_in_origin_SD", {}).get("value"),
            "standardized_shift_missing_reason": state.get("standardized_shift_in_origin_SD", {}).get("reason"),
            "model_eligible": model_eligible,
            "status": state["status"], "skip_reason": state["skip_reason"],
            "n_origin_total": state["n_origin_total"],
            "n_future_total": state["n_future_total"],
            "n_origin_used": state.get("n_origin_used"),
            "n_future_used": state.get("n_future_used"),
        })
    return rows


def _verify_seals(C, forward):
    model_path = C.ROOT / "models/H2_MATURITY.npz"
    metadata_path = model_path.with_suffix(".json")
    training_path = C.ROOT / "models/H2_TRAINING_SEAL.json"
    seal = _read_json(training_path)
    if seal.get("cutoff") != 9.5 or seal.get("target_used") is not False:
        raise ValueError("H2 training seal does not certify source-only E9.5 cutoff")
    scorer_sha = seal.get("code_SHA", {}).get("maturity_model.py")
    if not isinstance(scorer_sha, str) or len(scorer_sha) != 64:
        raise ValueError("H2 training seal must record maturity_model.py code_SHA")
    # Lock only the actual frozen model implementation, not the evolving
    # audit/report scripts or the entire src directory snapshot.
    expected = {model_path: seal["model_SHA"], metadata_path: seal["metadata_SHA"],
                C.ROOT / "src/maturity_model.py": scorer_sha}
    generation_path = C.ROOT / "experiments/H2/GENERATION_COMPLETE.json"
    if forward:
        generation = _read_json(generation_path)
        if (generation.get("window") != "H2" or generation.get("cutoff") != 9.5 or
                generation.get("all_variants_source_only") is not True or
                generation.get("scorer_imported") is not False):
            raise ValueError("H2 generation seal is missing source-only certification")
        if not generation.get("packets"):
            raise ValueError("H2 generation seal has no prediction packets")
        for group in ("packets", "alias_files"):
            for name, digest in generation.get(group, {}).items():
                if Path(name).name != name:
                    raise ValueError("Unexpected path in generation seal")
                expected[generation_path.parent / name] = digest
    for path, digest in expected.items():
        if C.sha(path) != digest:
            raise ValueError(f"Sealed input hash mismatch: {path}")
    provenance = {str(path): digest for path, digest in expected.items()}
    provenance[str(training_path)] = C.sha(training_path)
    if forward:
        provenance[str(generation_path)] = C.sha(generation_path)
    return model_path, seal, provenance


def _score_stage(C, model, stage, training_seal):
    # This is the sole expression loader in this evaluator. Never call from
    # any predictor; in particular do not use unit('H4') or inferred labels.
    if stage not in (9.5, 10.5):
        raise ValueError("Audit reads only E9.5 and admitted historical E10.5")
    import maturity_model as M
    from maturity_model import score_maturity, _nuisance, _matrix

    scorer_path = Path(M.__file__).resolve()
    if (scorer_path != (C.ROOT / "src/maturity_model.py").resolve() or
            C.sha(scorer_path) != training_seal["code_SHA"]["maturity_model.py"]):
        raise ValueError("Imported maturity scorer differs from the exact H2 training code SHA")
    x, raw_labels, ids, binding = C.core.official(stage)
    labels, ids = np.asarray(raw_labels), np.asarray(ids)
    if (labels.ndim != 1 or ids.ndim != 1 or len(labels) != x.shape[0] or
            len(ids) != len(labels) or labels.dtype.kind not in "UO" or
            any(not isinstance(label, (str, np.str_)) for label in labels)):
        raise ValueError("Official loader must supply exact native string labels and aligned IDs")
    if x.shape[1] != len(model["genes"]):
        raise ValueError("Official expression differs from the frozen H2 gene panel")
    if stage == 9.5:
        if binding.get("sha256") != training_seal["origin"].get("sha256"):
            raise ValueError("E9.5 source binding differs from H2 training seal")
        if C.digest(ids) != training_seal["origin_ids_SHA"]:
            raise ValueError("E9.5 source cell identity/order differs from H2 training seal")
    stage_states, sample_rows = {}, []
    for label in np.unique(labels):
        label = str(label)
        rows = np.flatnonzero(labels == label)
        stage_states[label] = {"n_total": len(rows)}
        state = model["states"].get(label)
        if state is None or not state.get("eligible"):
            continue
        # Sort IDs before sampling so selection does not depend on row order.
        rows = rows[np.argsort(ids[rows].astype(str), kind="stable")]
        token = repr((SAMPLE_SEED, "forward_audit", stage, label)).encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(token).digest()[:8], "little"))
        if len(rows) > MAX_CELLS_PER_STATE:
            rows = rows[np.sort(rng.choice(len(rows), MAX_CELLS_PER_STATE, replace=False))]
        sample_rows.extend(rows.tolist())
    sampled = np.asarray(sample_rows, dtype=np.intp)
    sample_x, sample_labels, sample_ids = _matrix(x[sampled]), labels[sampled], ids[sampled]
    del x, labels, raw_labels, ids
    clear_cache = getattr(C.core.official, "cache_clear", None)
    if clear_cache is not None:
        clear_cache()
    gc.collect()
    if sampled.size:
        scores, eligible, diag = score_maturity(model, sample_x, sample_labels)
        if not eligible.all():
            raise ValueError("Frozen eligible exact-state sample unexpectedly fell back")
        nuisance = _nuisance(sample_x, model["cycle_gene_indices"])
        for label in np.unique(sample_labels):
            rows = np.flatnonzero(sample_labels == label)
            label = str(label)
            stage_states[label].update({
                "n_used": len(rows), "scores": scores[rows].astype(float),
                "nuisance_spearman": _spearman(scores[rows], nuisance[rows],
                                               model["nuisance_names"], model["cycle_gene_indices"]),
                "scoring_diagnostic": diag["states"][label],
                "sample_ID_SHA": C.digest(sample_ids[rows].astype(str)),
            })
    del sample_x
    gc.collect()
    return stage_states, binding


def run(metadata_only=False, output=None):
    """Acquire main's nonblocking numeric lock and write JSON plus forward CSV.

    No waiting, refitting, overwrite, prediction writes or feedback callbacks.
    ``--metadata-only`` never calls an expression loader. Default mode requires
    generation completion before recursively thawing/scoring the frozen model.
    """
    import common as C

    C.command()
    filename = "H2_MATURITY_CONFOUND_METADATA.json" if metadata_only else "H2_MATURITY_CONFOUND_AUDIT.json"
    destination = Path(output) if output else C.ROOT / "evidence" / filename
    if not destination.is_absolute():
        destination = C.ROOT / destination
    if not destination.resolve().is_relative_to(C.ROOT.resolve()):
        raise ValueError("Audit output must stay in the V13 run directory")
    if destination.exists():
        raise FileExistsError(destination)
    forward_csv_path = C.ROOT / "evidence/MATURITY_FORWARD_DIRECTION.csv"
    if not metadata_only and destination.resolve() == forward_csv_path.resolve():
        raise ValueError("JSON output must differ from the flat forward CSV")
    with C.lock():
        if not metadata_only and forward_csv_path.exists():
            raise FileExistsError(forward_csv_path)
        model_path, training_seal, provenance = _verify_seals(C, not metadata_only)
        # A recursive thaw is essential: genes and nested parent parameters
        # are array references in the JSON, not direct fields in the NPZ.
        model = C.thaw_tree(model_path)
        source_scoring_path = C.ROOT / "evidence/H2_MATURITY_SCORING.json"
        source_diag = _read_json(source_scoring_path) if source_scoring_path.exists() else None
        if source_diag is not None:
            provenance[str(source_scoring_path)] = C.sha(source_scoring_path)
        report = metadata_audit(model, source_diag)
        report.update({
            "created": C.now(), "evidence_class": "POSTSEAL_HISTORICAL_DEV_AUDIT",
            "mode": "METADATA_ONLY" if metadata_only else "POSTSEAL_FORWARD_CHECK",
            "input_SHA": provenance, "audit_code_SHA": C.sha(Path(__file__)),
            "model_scorer_code_lock": {
                "path": str(C.ROOT / "src/maturity_model.py"),
                "SHA": training_seal["code_SHA"]["maturity_model.py"],
                "policy": "Exact recorded H2 maturity_model SHA; audit code version tracked separately",
            },
            "model_training_cutoff": 9.5, "model_updated": False,
            "predictions_updated": False, "prediction_feedback": False,
            "model_hyperparameter_gate_or_budget_selection": False,
            "official_calls": 0, "hidden_E12_5_reads": 0,
            "V10_MODULE_SELECT_distinction": {
                "old": "Quota-preserving KMeans strata in eight source-space coordinates "
                       "plus eight source program summaries, selecting original wf within strata; "
                       "not a supervised scalar maturity direction",
                "H2_LCMT": "Exact-state past/origin pairwise age ranking conditional on parent, "
                           "TRAIN nuisance residualization and held-cell DEV gates; bounded positive-score swaps",
                "shared": "Source-only cell selection and frozen D3 expression transport",
                "equivalence_claim": False,
                "reviewed_source": str(C.V10 / "src/train_candidates.py"),
                "reviewed_selector": str(C.V10 / "src/alpha_selector.py"),
            },
        })
        for relative in ("src/train_candidates.py", "src/alpha_selector.py"):
            path = C.V10 / relative
            if path.exists():
                report["input_SHA"][str(path)] = C.sha(path)
        if metadata_only:
            report["forward_check"] = {"status": "NOT_RUN_METADATA_ONLY", "target_expression_read": False}
        else:
            np.testing.assert_array_equal(np.asarray(model["genes"], str), C.core.panel())
            origin, origin_binding = _score_stage(C, model, 9.5, training_seal)
            future, future_binding = _score_stage(C, model, 10.5, training_seal)
            report["forward_check"] = compare_states(model, origin, future)
            report["forward_check"].update({
                "origin_stage": 9.5, "future_stage": 10.5,
                "origin_binding": origin_binding, "future_binding": future_binding,
                "min_cells_per_state": MIN_CELLS_PER_STATE,
                "max_cells_per_state_per_stage": MAX_CELLS_PER_STATE,
                "sample_seed": SAMPLE_SEED,
                "maturity_score": "Frozen score_maturity output tanh in [-1,1]; no rescaling or refit",
                "standardized_shift_null": 0, "AUC_null": .5, "centered_AUC_null": 0,
                "null_shift_meaning": "0 means unchanged mean score, not zero biological age",
                "matching": "Exact raw native celltype strings only; no ontology substitution",
                "source_caveat": "E9.5 versus E10.5 is also a file contrast; even a positive "
                                 "forward result does not identify an age effect independent of source",
                "origin_caveat": "E9.5 includes H2 TRAIN and held-cell DEV cells; no new origin holdout claim",
                "target_expression_read": True, "target_use": "Historical evaluation after H2 generation seal only",
            })
            # Recheck immutable seals/model after scoring; do not publish a
            # report against artifacts that changed during the audit.
            for path, digest in provenance.items():
                if C.sha(path) != digest:
                    raise ValueError(f"Input changed during audit: {path}")
            if report["forward_check"]["summary"]["status"] == "EVALUATED":
                C.table(forward_csv_path, _forward_csv_rows(model, report["forward_check"]))
                report["forward_check"]["flat_evidence"] = {
                    "path": str(forward_csv_path), "SHA": C.sha(forward_csv_path),
                    "eligible": "True only for frozen-model-eligible, actually evaluated exact-state pairs",
                    "AUC": "P(future score > origin score) + 0.5 ties; null 0.5",
                    "standardized_shift": "Future-minus-origin mean / origin sample SD; null 0",
                }
            else:
                report["forward_check"]["flat_evidence"] = {
                    "status": "NOT_WRITTEN_NO_EVALUABLE_EXACT_NATIVE_STATE_PAIRS"}
        C.save(destination, report)
    print("MATURITY_CONFOUND_AUDIT_COMPLETE", destination, flush=True)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true",
                        help="Read trained H2 model/diagnostic metadata; do not open expression")
    parser.add_argument("--output", type=Path, help="New JSON report path inside V13 root")
    args = parser.parse_args()
    run(metadata_only=args.metadata_only, output=args.output)
