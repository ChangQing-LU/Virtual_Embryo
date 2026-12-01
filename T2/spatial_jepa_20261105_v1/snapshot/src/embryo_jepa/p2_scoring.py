"""Public P2 T1/T2/T3 aggregation, independent of historical local scoring.

Sources checked on 2026-10-28:
https://virtualembryo.ai/challenge/evaluation?section=scoring&task=1
https://virtualembryo.ai/challenge/evaluation?section=scoring&task=2
https://virtualembryo.ai/challenge/evaluation?section=scoring&task=3
The hyperbolic transform is also documented in veckit/common/core_metrics.py.

This module aggregates supplied raw metrics. It does not reproduce the hidden
organizer cohort, metric sampling, or probe, so matching this formula alone does
not establish an exact replay of a leaderboard result.
"""

from collections.abc import Mapping
import math
from numbers import Real


WEIGHTS = {
    "T1": {"de_score": 0.25, "de_direction": 0.25, "mmd_u": 0.30, "variogram": 0.20},
    "T2": {
        "de_score": 0.125, "de_direction": 0.125, "mmd_u": 0.15, "variogram": 0.10,
        "d2_shape": 1 / 12, "occupancy_dice": 1 / 12, "scale_log_ratio": 1 / 12,
        "neighborhood_mmd": 0.25,
    },
    "T3": {
        "de_score": 0.30, "de_direction": 0.25, "severity_slope": 0.25,
        "mmd_u": 0.12, "variogram": 0.08,
    },
}
HIGHER_IS_BETTER = frozenset({"de_score", "de_direction", "occupancy_dice"})
ABSOLUTE_METRICS = frozenset({"scale_log_ratio", "severity_slope"})
MINIMUM_ANCHOR_GAP = 1e-12


def _numeric(value, description):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{description} must be a real numeric scalar")
    return float(value)


def _oriented(metric, value):
    if metric in ABSOLUTE_METRICS:
        return -abs(value)
    return value if metric in HIGHER_IS_BETTER else -value


def _anchors(anchors, task):
    if not isinstance(anchors, Mapping):
        raise ValueError("Anchors must be a mapping")
    declared = set(WEIGHTS[task])
    if set(anchors) == {"floor", "ceiling"}:
        if any(not isinstance(anchors[key], Mapping) or set(anchors[key]) != declared
               for key in ("floor", "ceiling")):
            raise ValueError("Floor and ceiling mappings must contain exactly the ranked task metrics")
        entries = {metric: {key: anchors[key][metric] for key in ("floor", "ceiling")}
                   for metric in WEIGHTS[task]}
    else:
        if set(anchors) != declared:
            raise ValueError("Anchors must contain exactly the ranked task metrics")
        entries = anchors
    result = {}
    for metric in WEIGHTS[task]:
        entry = entries[metric]
        if not isinstance(entry, Mapping) or set(entry) != {"floor", "ceiling"}:
            raise ValueError(f"Anchor {metric} must specify only floor and ceiling")
        floor = _numeric(entry["floor"], f"Anchor {metric}.floor")
        ceiling = _numeric(entry["ceiling"], f"Anchor {metric}.ceiling")
        if not math.isfinite(floor) or not math.isfinite(ceiling):
            raise ValueError(f"Anchor {metric} must be finite")
        floor, ceiling = _oriented(metric, floor), _oriented(metric, ceiling)
        gap = ceiling - floor
        if not math.isfinite(gap) or gap < MINIMUM_ANCHOR_GAP:
            raise ValueError(f"Anchor {metric} requires a ceiling better than floor and a nonzero gap")
        result[metric] = (ceiling, gap)
    return result


def _aggregate(skills, task):
    return 100.0 * math.fsum(weight * skills[metric] for metric, weight in WEIGHTS[task].items())


def score(raw, anchors, task):
    """Return ``{score, skills, missing_metrics}`` using the published P2 rule.

``raw`` maps metric names to scalar raw values and may include unranked
diagnostics. Anchors accept either ``metric: {floor, ceiling}`` or two mappings
``{floor: {metric: value}, ceiling: {metric: value}}``. All ranked anchors are
validated even when the corresponding raw value is unavailable.

Missing keys, None, NaN and nonfinite raw values earn skill 0 with their original
weight retained. Malformed nonnumeric values raise instead of being coerced.
The floor earns 0.5; the ceiling and better values earn 1. Scale log ratios,
severity log slopes and their anchors use absolute values before comparison.
T3 ranks exactly five expression metrics; spatial diagnostics are unranked.
No rounding is applied before or after aggregation.
"""
    if task not in WEIGHTS:
        raise ValueError("Public P2 aggregation supports only T1, T2 and T3")
    if not isinstance(raw, Mapping):
        raise ValueError("Raw metrics must be a mapping")
    calibrated = _anchors(anchors, task)
    skills, missing = {}, []
    for metric in WEIGHTS[task]:
        value = raw.get(metric)
        if value is not None:
            value = _numeric(value, f"Raw metric {metric}")
        if value is None or not math.isfinite(value):
            skills[metric] = 0.0
            missing.append(metric)
            continue
        ceiling, gap = calibrated[metric]
        distance = max(0.0, ceiling - _oriented(metric, value))
        # Scaling the two positive distances avoids overflow in their sum.
        scale = max(gap, distance)
        skills[metric] = (gap / scale) / (gap / scale + distance / scale)
    return {"score": _aggregate(skills, task), "skills": skills, "missing_metrics": missing}
