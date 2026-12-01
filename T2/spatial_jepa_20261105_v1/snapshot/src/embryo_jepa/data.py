"""Explicit source roles, row partitions, fixed panels, and label-free exports."""

from dataclasses import dataclass
from pathlib import Path
import json

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from .artifacts import array_sha, sha, write_json


@dataclass
class Population:
    X: sparse.csr_matrix
    C: np.ndarray | None
    labels: np.ndarray
    genes: list[str]
    rows: np.ndarray
    source_sha: str

    def dense(self, rows):
        return self.X[rows].toarray().astype(np.float32)


def partition(n, spec):
    if not spec:
        return np.arange(n)
    if set(spec) != {"part", "fraction", "seed"} or spec["part"] not in {"train", "test"}:
        raise ValueError("Explicit train/test cell partition required")
    if not 0 < spec["fraction"] < 1:
        raise ValueError("Invalid partition fraction")
    order = np.random.default_rng(spec["seed"]).permutation(n)
    cut = int(n * spec["fraction"])
    return np.sort(order[:cut] if spec["part"] == "train" else order[cut:])


def input_manifest(config, data_root):
    root = Path(data_root).resolve()
    panel_path = (root / config["panel"]).resolve()
    genes = panel_path.read_text().splitlines()
    if not genes or len(genes) != len(set(genes)) or any(not g.strip() for g in genes):
        raise ValueError("Invalid fixed gene panel")
    records = {}
    hashes = {}
    for role, spec in config["inputs"].items():
        demo_allowed = (
            config["name"].startswith("demo_")
            and spec.get("origin") == "synthetic"
            and (root / "NOTICE.json").is_file()
            and json.loads((root / "NOTICE.json").read_text()).get("synthetic") is True
        )
        if spec.get("origin") != "official" and not demo_allowed:
            raise ValueError("External data are not admitted to the first implementation")
        if set(spec) - {"file", "origin", "partition"}:
            raise ValueError(f"Unknown input fields: {role}")
        path = (root / spec["file"]).resolve()
        value = ad.read_h5ad(path, backed="r")
        try:
            n, g = value.shape
            if not value.var_names.is_unique or set(genes) - set(value.var_names.astype(str)):
                raise ValueError(f"Missing/duplicate genes in {role}")
            if config["task"] != "T1" and "spatial_3D" not in value.obsm:
                raise ValueError(f"Missing spatial_3D in {role}")
        finally:
            value.file.close()
        if str(path) not in hashes:
            hashes[str(path)] = sha(path)
        rows = partition(n, spec.get("partition"))
        records[role] = {
            "path": str(path),
            "sha256": hashes[str(path)],
            "shape": [n, g],
            "rows": rows.tolist(),
            "partition": spec.get("partition"),
            "origin": spec["origin"],
        }
    # Byte-identical aliases count as the same source, even through renamed copies/symlinks.
    if "target" in records:
        target = records["target"]
        for role, record in records.items():
            if role != "target" and record["sha256"] == target["sha256"]:
                if np.intersect1d(record["rows"], target["rows"]).size:
                    raise PermissionError(f"Target rows overlap generation role {role}")
    return {
        "genes": genes,
        "panel_sha256": sha(panel_path),
        "roles": records,
        "boundary": "Application reader with explicit row partitions; not an OS sandbox",
    }


class Reader:
    def __init__(self, manifest, allowed_roles, log):
        self.manifest = manifest
        self.allowed = set(allowed_roles)
        self.log = Path(log)
        self.checked = set()

    def read(self, role, cap=None, seed=0):
        if role not in self.allowed:
            raise PermissionError(f"Role forbidden in this process: {role}")
        record = self.manifest["roles"][role]
        path = Path(record["path"]).resolve()
        if str(path) not in self.checked:
            if sha(path) != record["sha256"]:
                raise ValueError(f"Input bytes changed: {role}")
            self.checked.add(str(path))
        rows = np.asarray(record["rows"], dtype=np.int64)
        if cap is not None and cap < len(rows):
            rows = np.sort(np.random.default_rng(seed).choice(rows, cap, replace=False))
        genes = self.manifest["genes"]
        value = ad.read_h5ad(path, backed="r")
        try:
            indices = value.var_names.get_indexer(genes)
            blocks = [
                sparse.csr_matrix(value.X[rows[start : start + 128], :])[:, indices]
                for start in range(0, len(rows), 128)
            ]
            x = sparse.vstack(blocks, format="csr", dtype=np.float32)
            c = (
                np.asarray(value.obsm["spatial_3D"][rows], dtype=np.float64)[:, :3]
                if "spatial_3D" in value.obsm
                else None
            )
            labels = (
                value.obs["celltype"].iloc[rows].astype(str).to_numpy()
                if "celltype" in value.obs
                else np.full(len(rows), "unknown")
            )
        finally:
            value.file.close()
        if not np.isfinite(x.data).all() or np.any(x.data < 0):
            raise ValueError(f"Invalid normalized expression: {role}")
        if np.any(np.asarray(x.sum(1)).ravel() <= 0):
            raise ValueError(f"Zero-library input rows: {role}")
        if c is not None and (c.shape != (len(rows), 3) or not np.isfinite(c).all()):
            raise ValueError(f"Invalid coordinates: {role}")
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("a") as handle:
            handle.write(
                json.dumps(
                    {
                        "role": role,
                        "source_sha256": record["sha256"],
                        "rows_sha256": array_sha(rows),
                        "cells": len(rows),
                    }
                )
                + "\n"
            )
        return Population(x, c, labels, genes, rows, record["sha256"])


def export(path, x, coords, genes, metadata, source_ids, source_rows):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != len(genes) or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Invalid predicted expression")
    if len(set(genes)) != len(genes) or len(source_rows) != len(x) or len(source_ids) != len(x):
        raise ValueError("Invalid panel/provenance")
    identity = np.asarray([f"{s}:{r}" for s, r in zip(source_ids, source_rows)])
    if len(set(identity)) != len(identity):
        raise ValueError("Repeated source cells; explicit replacement is not supported")
    value = ad.AnnData(
        x, obs=pd.DataFrame(index=[f"pred_{i}" for i in range(len(x))]), var=pd.DataFrame(index=genes)
    )
    if coords is not None:
        c = np.asarray(coords)
        if c.shape != (len(x), 3) or not np.isfinite(c).all():
            raise ValueError("Invalid predicted coordinates")
        value.obsm["spatial_3D"] = c
    value.uns["method"] = metadata["method"]
    value.uns["prediction_kind"] = "research_candidate"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    value.write_h5ad(tmp, compression="gzip")
    tmp.rename(path)
    support_path = path.with_suffix(".support.npz")
    np.savez_compressed(
        support_path, source=np.asarray(source_ids, dtype=str), rows=np.asarray(source_rows, dtype=np.int64)
    )
    qc = {
        "shape": list(x.shape),
        "expression_sha256": array_sha(x),
        "zero_fraction": float(np.mean(x == 0)),
        "unique_donors": len(set(identity)),
        "library_quantiles": np.quantile(np.expm1(x.astype(float)).sum(1), [0, 0.5, 1]).tolist(),
    }
    if coords is not None:
        c = np.asarray(coords)
        canonical = c[np.lexsort((c[:, 2], c[:, 1], c[:, 0]))]
        qc.update(
            coordinate_multiset_sha256=array_sha(canonical),
            rms=float(np.sqrt(np.mean(np.sum((c - c.mean(0)) ** 2, axis=1)))),
        )
    write_json(path.with_suffix(".json"), {**metadata, "qc": qc})
    return {
        "file": path.name,
        "sha256": sha(path),
        "support_file": support_path.name,
        "support_sha256": sha(support_path),
        "metadata_sha256": sha(path.with_suffix(".json")),
        "method": metadata["method"],
        "seed": metadata["seed"],
        "qc": qc,
    }
