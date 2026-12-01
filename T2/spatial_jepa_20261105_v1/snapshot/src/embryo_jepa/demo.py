"""Synthetic fixtures exercise contracts only; they are not biological evidence."""

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from .artifacts import write_json


def make_demo(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    genes = [f"gene_{g:03d}" for g in range(64)]
    (directory / "panel.txt").write_text("\n".join(genes) + "\n")
    rng = np.random.default_rng(42)
    program = rng.gamma(2, 2, (3, 64))
    centers = np.asarray([[2, 0, 0], [-1, 2, 0], [-1, -2, 1]])
    for index, (name, time, ko) in enumerate(
        [
            ("early", 0.0, False),
            ("middle", 0.4, False),
            ("late", 1.0, False),
            ("future", 1.6, False),
            ("ko", 1.0, True),
        ]
    ):
        local = np.random.default_rng(100 + index)
        state = local.integers(0, 3, 640)
        rates = program[state].copy()
        rates[:, :12] *= 1 + 0.7 * time
        if ko:
            rates[state == 0, :12] *= 0.2
            rates[state == 1, 12:24] *= 2
        counts = local.poisson(rates).astype(float)
        x = np.log1p(counts / counts.sum(1, keepdims=True) * 10000).astype(np.float32)
        labels = np.asarray(["V-CM", "Blood", "Foregut"])[state]
        value = ad.AnnData(
            sparse.csr_matrix(x),
            obs=pd.DataFrame({"celltype": labels}, index=[f"{name}_{i}" for i in range(len(x))]),
            var=pd.DataFrame(index=genes),
        )
        value.obsm["spatial_3D"] = (centers[state] + local.normal(0, 0.3, (len(x), 3))) * (1 + time)
        value.write_h5ad(directory / f"{name}.h5ad")
    write_json(
        directory / "NOTICE.json", {"synthetic": True, "purpose": "Contract tests; no scientific conclusions"}
    )
