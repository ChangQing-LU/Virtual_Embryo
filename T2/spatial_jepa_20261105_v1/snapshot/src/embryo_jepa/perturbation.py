"""State coverage and effective-change diagnostics for bounded shift readouts."""

from collections import Counter

import numpy as np


def state_coverage(wt_labels, ko_labels, query_labels, minimum_cells):
    wt, ko, query = map(Counter, (wt_labels, ko_labels, query_labels))
    rows = []
    for label, n in sorted(query.items()):
        supported = min(wt[label], ko[label]) >= minimum_cells
        rows.append(
            {"state": str(label), "wt": wt[label], "ko": ko[label], "query": n, "supported": supported}
        )
    supported_cells = sum(r["query"] for r in rows if r["supported"])
    return {
        "matching": "exact labels; no inferred biological aliases",
        "states": rows,
        "query_cells": len(query_labels),
        "supported_cells": supported_cells,
        "supported_fraction": supported_cells / len(query_labels),
    }


def effect_diagnostics(before, after):
    changed = before != after
    return {
        "changed_values": int(changed.sum()),
        "changed_cells": int(changed.any(axis=1).sum()),
        "changed_cell_fraction": float(changed.any(axis=1).mean()),
        "activated_values": int(((before == 0) & (after > 0)).sum()),
        "maximum_absolute_log_change": float(np.max(np.abs(after - before))),
    }
