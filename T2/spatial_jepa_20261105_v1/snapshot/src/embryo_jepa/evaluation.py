"""Frozen raw metric panels and explicitly local, paired development scores."""

import csv
import importlib.util
from pathlib import Path
import time

import anndata as ad
import numpy as np

from .artifacts import ROOT, read_json, write_json, sha, locked_run, step, resources
from .data import Reader


WEIGHTS = {
    "T1": {"de_score": 0.25, "de_direction": 0.25, "mmd_u": 0.30, "variogram": 0.20},
    "T2": {
        "de_score": 0.125,
        "de_direction": 0.125,
        "mmd_u": 0.15,
        "variogram": 0.10,
        "d2_shape": 1 / 12,
        "occupancy_dice": 1 / 12,
        "scale_log_ratio": 1 / 12,
        "neighborhood_mmd": 0.25,
    },
    "T3": {"de_score": 0.30, "de_direction": 0.25, "severity_slope": 0.25, "mmd_u": 0.12, "variogram": 0.08},
}
HIGHER = {"de_score", "de_direction", "occupancy_dice"}
ABSOLUTE = {"scale_log_ratio", "severity_slope"}


def oriented(metric, value):
    return float(value) if metric in HIGHER else -abs(float(value)) if metric in ABSOLUTE else -float(value)


def local_score(raw, floor, ceiling, task):
    skills = {}
    invalid = []
    for metric, weight in WEIGHTS[task].items():
        values = [v.get(metric) for v in (raw, floor, ceiling)]
        if any(v is None or not np.isfinite(v) for v in values):
            invalid.append(metric)
            continue
        value, f, c = [oriented(metric, v) for v in values]
        if c - f <= 1e-8:
            invalid.append(metric)
            continue
        distance = max(0.0, c - value)
        skills[metric] = (c - f) / (c - f + distance)
    return {
        "local_formula_score": None
        if invalid
        else 100 * sum(WEIGHTS[task][m] * s for m, s in skills.items()),
        "skills": skills,
        "invalid_anchor_metrics": invalid,
        "interpretation": "Development score with local anchors, not an official leaderboard score",
    }


def metric_loader(task):
    path = ROOT / "src/embryo_jepa/_vendor/veckit/score_h5ad.py"
    spec = importlib.util.spec_from_file_location("embryo_locked_scorer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._load_task_metrics(task)


def load_prediction(run, record, genes):
    path = run / "predictions" / record["file"]
    if sha(path) != record["sha256"]:
        raise ValueError("Frozen prediction changed before scoring")
    value = ad.read_h5ad(path)
    if value.var_names.tolist() != genes or "celltype" in value.obs:
        raise ValueError("Prediction panel/label contract violated")
    x = value.X.toarray() if hasattr(value.X, "toarray") else np.asarray(value.X)
    c = np.asarray(value.obsm["spatial_3D"]) if "spatial_3D" in value.obsm else None
    return x, c


def evaluate(run):
    run = Path(run).resolve()
    config, manifest = locked_run(run)
    generated = read_json(run / "GENERATE_COMPLETE.json")
    if "target" not in manifest["roles"]:
        raise ValueError("Generation-only contract has no evaluation target")
    with step(run, "EVALUATE"):
        start = time.monotonic()
        metrics, panel = metric_loader(config["task"])
        reader = Reader(manifest, {"target"}, run / "evaluation_access.jsonl")
        output = []
        baseline_name = {"T1": "copy_uniform", "T2": "copy", "T3": "wt_identity"}[config["task"]]
        for seed in config["seeds"]:
            records = [r for r in generated["predictions"] if r["seed"] == seed]
            base = next(r for r in records if r["method"] == baseline_name)
            reference, ref_c = load_prediction(run, base, manifest["genes"])
            n = config["evaluation_cells"]
            target = reader.read("target", cap=2 * n, seed=seed + 91000)
            if len(target.labels) != 2 * n:
                raise ValueError("Insufficient target rows for disjoint truth/ceiling samples")
            order = np.random.default_rng(seed + 92000).permutation(2 * n)
            truth, ceiling = order[:n], order[n:]
            tx, cx = target.dense(truth), target.dense(ceiling)
            tc = None if target.C is None else target.C[truth]
            cc = None if target.C is None else target.C[ceiling]
            labels = target.labels[truth]
            probe = metrics.train_frozen_probe(tx, labels)

            def score(x, c):
                dummy = np.full(len(x), "NA")
                if config["task"] == "T1":
                    return panel.score_task1_v2(x, dummy, tx, labels, reference, probe=probe, seed=seed)
                if config["task"] == "T2":
                    return panel.score_task2_v2(
                        x, c, dummy, tx, tc, labels, reference, probe=probe, seed=seed
                    )
                return panel.score_task3_v2(x, c, dummy, tx, tc, labels, reference, probe=probe, seed=seed)

            floor_score, ceiling_score = score(reference, ref_c), score(cx, cc)
            write_json(
                run / "evaluation" / f"partition_seed{seed}.json",
                {
                    "truth_source_rows": target.rows[truth],
                    "ceiling_source_rows": target.rows[ceiling],
                    "target_sha256": target.source_sha,
                    "reference_prediction": base,
                    "probe_fit": "truth only, evaluation process",
                    "floor": floor_score,
                    "ceiling": ceiling_score,
                },
            )
            for record in records:
                x, c = load_prediction(run, record, manifest["genes"])
                raw = floor_score if record["method"] == baseline_name else score(x, c)
                row = {
                    "method": record["method"],
                    "seed": seed,
                    "raw": raw,
                    **local_score(raw, floor_score, ceiling_score, config["task"]),
                }
                output.append(row)
                print(f"scored {record['method']} seed={seed}: {row['local_formula_score']}", flush=True)
        write_json(
            run / "SCORES.json",
            {
                "task": config["task"],
                "ranked_weights": WEIGHTS[config["task"]],
                "rows": output,
                "generation_manifest_sha256": sha(run / "GENERATE_COMPLETE.json"),
                "scope": config["evaluation_scope"],
                "resources": resources(start),
            },
        )
        write_json(
            run / "EVALUATE_COMPLETE.json", {"scores_sha256": sha(run / "SCORES.json"), **resources(start)}
        )


def report(run):
    run = Path(run).resolve()
    config, _ = locked_run(run)
    with step(run, "REPORT"):
        start = time.monotonic()
        generated = read_json(run / "GENERATE_COMPLETE.json")
        lines = [
            f"# {config['name']}",
            "",
            config["evaluation_scope"],
            "",
            f"生成 {len(generated['predictions'])} 份候选；不自动上传比赛。",
            "",
        ]
        summary = {
            "task": config["task"],
            "predictions": len(generated["predictions"]),
            "effectiveness": "not established",
            "scope": config["evaluation_scope"],
        }
        if (run / "SCORES.json").exists():
            scored = read_json(run / "SCORES.json")
            rows = scored["rows"]
            metric_names = sorted({k for row in rows for k in row["raw"]})
            with (run / "metrics.csv").open("x", newline="") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=["method", "seed", "local_formula_score"] + metric_names
                )
                writer.writeheader()
                for row in rows:
                    writer.writerow(
                        {
                            "method": row["method"],
                            "seed": row["seed"],
                            "local_formula_score": row["local_formula_score"],
                            **row["raw"],
                        }
                    )
            lines += [
                "本地综合分使用当前开发折的 floor/ceiling，不能当作官方分数。",
                "",
                "| 方法 | 有效分数数 | 本地均分 | 种子间 SD |",
                "| --- | ---: | ---: | ---: |",
            ]
            means = {}
            for method in dict.fromkeys(r["method"] for r in rows):
                values = [
                    r["local_formula_score"]
                    for r in rows
                    if r["method"] == method and r["local_formula_score"] is not None
                ]
                means[method] = float(np.mean(values)) if values else None
                std = float(np.std(values, ddof=1)) if len(values) > 1 else None
                lines.append(f"| {method} | {len(values)} | {means[method]} | {std} |")
            pairs = []
            controls = config["paired_controls"]
            for candidate, control in controls:
                for seed in config["seeds"]:
                    a = next(r for r in rows if r["method"] == candidate and r["seed"] == seed)
                    b = next(r for r in rows if r["method"] == control and r["seed"] == seed)
                    delta = {
                        m: (
                            None
                            if a["raw"].get(m) is None or b["raw"].get(m) is None
                            else float(a["raw"][m]) - float(b["raw"][m])
                        )
                        for m in WEIGHTS[config["task"]]
                    }
                    pairs.append(
                        {
                            "candidate": candidate,
                            "control": control,
                            "seed": seed,
                            "raw_delta": delta,
                            "local_score_delta": None
                            if a["local_formula_score"] is None or b["local_formula_score"] is None
                            else a["local_formula_score"] - b["local_formula_score"],
                        }
                    )
            write_json(run / "paired_effects.json", pairs)
            summary.update(
                local_means=means, invalid_anchor_rows=sum(bool(r["invalid_anchor_metrics"]) for r in rows)
            )
            lines += [
                "",
                "全部原始分项见 metrics.csv；配对差值见 paired_effects.json。",
                "缺失值或无效 anchors 不重加权凑总分。种子重复不是独立生物重复。",
                "本轮是工程/开发比较，不自动晋级，不宣称跨时间或跨扰动泛化。",
            ]
        else:
            lines += ["未读取目标、未评分；当前仅完成生成和输出契约检查。"]
        write_json(run / "SUMMARY.json", summary)
        (run / "REPORT.md").write_text("\n".join(lines) + "\n")
        write_json(
            run / "REPORT_COMPLETE.json", {"report_sha256": sha(run / "REPORT.md"), **resources(start)}
        )
