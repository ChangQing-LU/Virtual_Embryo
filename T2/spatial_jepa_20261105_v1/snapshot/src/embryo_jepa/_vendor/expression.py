"""Numerical functions extracted unchanged; provenance is recorded in SOURCES.json."""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq

def bounded_tilt(latent: np.ndarray, delta: np.ndarray, max_ratio: float = 2.0):
    """Match a mean displacement along its whitened direction, within a weight budget.

    The scalar exponential-family mean is monotone in beta. If the requested
    displacement is outside the bounded family, return its declared boundary
    solution and report the unmet displacement; never claim the target was met.
    """
    z, delta = np.asarray(latent, dtype=np.float64), np.asarray(delta, dtype=np.float64)
    if z.ndim != 2 or delta.shape != (z.shape[1],) or len(z) == 0:
        raise ValueError("Invalid program population/displacement")
    if not np.isfinite(z).all() or not np.isfinite(delta).all() or not 1 <= max_ratio <= 2:
        raise ValueError("Invalid finite values or weight ratio budget")
    scale = z.std(axis=0)
    supported = scale > 1e-6
    direction = np.divide(delta, scale, out=np.zeros_like(delta), where=supported)
    requested = float(np.linalg.norm(direction))
    weight = np.full(len(z), 1 / len(z), dtype=np.float64)
    report = {"requested_projection": requested, "unsupported_programs": int((~supported & (delta != 0)).sum()),
              "beta": 0.0, "achieved_projection": 0.0, "constraint_saturated": False}
    if requested > 0:
        standardized = np.divide(z - z.mean(axis=0), scale, out=np.zeros_like(z), where=supported)
        score = standardized @ (direction / requested)
        span = float(np.ptp(score))
        if span <= 1e-12:
            report["unidentifiable_projection"] = True
        else:
            upper = np.log(max_ratio) / span

            def weights(beta):
                value = np.exp(beta * (score - score.max()))
                return value / value.sum()

            achievable = float(weights(upper) @ score)
            if requested >= achievable:
                beta = upper
                report["constraint_saturated"] = requested > achievable + 1e-10
            else:
                beta = brentq(lambda b: float(weights(b) @ score) - requested, 0, upper, xtol=1e-12)
            weight = weights(beta)
            report.update(beta=float(beta), achieved_projection=float(weight @ score))
    ess = float(1 / np.square(weight).sum())
    ratio = float(weight.max() / weight.min())
    if ratio > max_ratio + 1e-9 or ess < .8 * len(z):
        raise ValueError("Tilt violates its weight/ESS budget")
    report.update(weight_ratio=ratio, effective_sample_size=ess, source_cells=len(z),
                  unmet_projection=max(0., requested - report["achieved_projection"]))
    return weight, report

def apply_gain(expression, gain):
    """Multiply linear expression and restore each donor total; zero rows are errors."""
    x, gain = np.asarray(expression, dtype=np.float32), np.asarray(gain, dtype=np.float64)
    if x.ndim != 2 or gain.shape not in {(x.shape[1],), (1, x.shape[1]), x.shape}:
        raise ValueError("Invalid expression/gain dimensions")
    if not np.isfinite(x).all() or np.any(x < 0) or not np.isfinite(gain).all() or np.any(gain < 0):
        raise ValueError("Nonfinite/negative expression or gain")
    linear = np.expm1(x.astype(np.float64))
    totals = linear.sum(axis=1)
    shifted = linear * gain
    changed_totals = shifted.sum(axis=1)
    if np.any(totals <= 0) or np.any(changed_totals <= 0):
        raise ValueError("Expression gain collapsed a donor; no replacement or fallback")
    if np.all(gain == 1):
        return x.copy()
    shifted *= (totals / changed_totals)[:, None]
    result = np.log1p(shifted).astype(np.float32)
    identity = np.broadcast_to(gain, x.shape)
    unchanged = np.all(identity == 1, axis=1)
    result[unchanged] = x[unchanged]
    if np.any(result[x == 0] != 0):
        raise AssertionError("Multiplicative readout activated a source zero")
    return result

def global_gain(mean, delta, strength, cap):
    mean, delta = np.asarray(mean, dtype=np.float64), np.asarray(delta, dtype=np.float64)
    if mean.shape != delta.shape or np.any(mean < 0) or not np.isfinite(mean).all() or not np.isfinite(delta).all():
        raise ValueError("Invalid global moments")
    if not np.isfinite(strength) or strength < 0 or not np.isfinite(cap) or cap < 1:
        raise ValueError("Invalid global strength/cap")
    desired = np.maximum(mean + strength * delta, 0)
    gain = np.divide(desired, mean, out=np.ones_like(desired), where=mean > 1e-12)
    return np.clip(gain, 0, cap)
