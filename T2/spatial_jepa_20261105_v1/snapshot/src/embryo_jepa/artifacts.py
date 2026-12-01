"""Immutable run identity, source locking and explicit failure records."""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import resource
import time
import traceback

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_sha(x):
    a = np.ascontiguousarray(x)
    h = hashlib.sha256(str((a.shape, a.dtype.str)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Immutable artifact exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("x") as handle:
        json.dump(jsonable(value), handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    tmp.rename(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def code_manifest():
    paths = sorted((ROOT / "src").rglob("*.py"))
    paths += [ROOT / "run.py", ROOT / "pyproject.toml", ROOT / "requirements.txt"]
    paths += sorted((ROOT / "provenance").glob("*.json"))
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def versions():
    return {
        p: importlib.metadata.version(p)
        for p in ["numpy", "scipy", "pandas", "anndata", "h5py", "scikit-learn", "torch", "threadpoolctl"]
    }


def locked_run(run):
    run = Path(run).resolve()
    frozen = read_json(run / "FROZEN.json")
    if frozen["code"] != code_manifest():
        raise ValueError("Source changed since freeze; use a new run ID")
    if frozen["environment"] != versions():
        raise ValueError("Dependency versions changed since freeze")
    if frozen["protocol_sha256"] != sha(run / "protocol.json"):
        raise ValueError("Frozen protocol was modified")
    if frozen["inputs_sha256"] != sha(run / "inputs.json"):
        raise ValueError("Frozen input manifest was modified")
    return read_json(run / "protocol.json"), read_json(run / "inputs.json")


@contextmanager
def step(run, name):
    run = Path(run)
    start = time.monotonic()
    lock = run / ".active"
    with lock.open("x") as handle:
        handle.write(name)
    try:
        if (run / f"{name}_COMPLETE.json").exists() or (run / f"{name}_FAILED.json").exists():
            raise FileExistsError(f"Step already attempted: {name}; use a new run")
        yield
    except BaseException as exc:
        failure = run / f"{name}_FAILED.json"
        if not failure.exists():
            write_json(
                failure,
                {
                    "exception": repr(exc),
                    "traceback": traceback.format_exc(),
                    "wall_seconds": time.monotonic() - start,
                },
            )
        raise
    finally:
        lock.unlink()


def resources(start):
    return {
        "wall_seconds": time.monotonic() - start,
        "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        "utc": datetime.now(timezone.utc).isoformat(),
    }
