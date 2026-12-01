"""Byte-exact historical predictions, deliberately separate from new model training."""

from pathlib import Path
import shutil

from .artifacts import ROOT, read_json, write_json, sha


def replay(name, output):
    output = Path(output)
    manifest = read_json(ROOT / "assets/references/manifest.json")
    item = manifest[name]
    source = ROOT / "assets/references" / item["file"]
    if sha(source) != item["sha256"]:
        raise ValueError("Historical reference hash mismatch")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as a, output.open("xb") as b:
        shutil.copyfileobj(a, b)
    if sha(output) != item["sha256"]:
        raise AssertionError("Reference replay failed")
    write_json(
        output.with_suffix(".reference.json"),
        {
            **item,
            "name": name,
            "operation": "byte-exact frozen prediction replay; not retraining or target transfer",
        },
    )
    print(f"replayed {name}: {output}; historical artifact only", flush=True)
