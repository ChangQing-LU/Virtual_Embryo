"""Explicit subprocess stages; no uploads, implicit datasets, or sibling imports."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from .artifacts import ROOT, read_json, versions, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Show environment; does not train")
    demo = commands.add_parser("make-demo", help="Generate synthetic contract-test inputs")
    demo.add_argument("--output", required=True, type=Path)
    for command in ["freeze", "all"]:
        p = commands.add_parser(command)
        p.add_argument("--config", required=True, type=Path)
        p.add_argument("--data-root", required=True, type=Path)
        p.add_argument("--run", required=True, type=Path)
    for command in ["generate", "evaluate", "report", "verify"]:
        p = commands.add_parser(command)
        p.add_argument("--run", required=True, type=Path)
    reference = commands.add_parser(
        "replay-reference", help="Export an explicitly bundled historical reference"
    )
    reference.add_argument("--name", required=True, choices=["O016", "AQ", "O037"])
    reference.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "doctor":
        import torch

        print(
            json.dumps(
                {
                    "python": sys.executable,
                    "versions": versions(),
                    "cuda": torch.cuda.is_available(),
                    "scheduler": {k: shutil.which(k) for k in ["sbatch", "bsub", "qsub"]},
                    "runtime_code_root": str(ROOT),
                    "sibling_imports_required": False,
                },
                indent=2,
            )
        )
    elif args.command == "make-demo":
        from .demo import make_demo

        make_demo(args.output)
    elif args.command == "freeze":
        from .runner import freeze

        freeze(args.config, args.data_root, args.run)
    elif args.command == "generate":
        from .runner import generate

        generate(args.run)
    elif args.command == "evaluate":
        from .evaluation import evaluate

        evaluate(args.run)
    elif args.command == "report":
        from .evaluation import report

        report(args.run)
    elif args.command == "verify":
        from .runner import verify

        result = verify(args.run)
        path = args.run / "VERIFIED.json"
        if not path.exists():
            write_json(path, result)
    elif args.command == "replay-reference":
        from .references import replay

        replay(args.name, args.output)
    elif args.command == "all":
        executable = [sys.executable, str(ROOT / "run.py")]
        subprocess.run(
            executable
            + [
                "freeze",
                "--config",
                str(args.config.resolve()),
                "--data-root",
                str(args.data_root.resolve()),
                "--run",
                str(args.run.resolve()),
            ],
            check=True,
        )
        phases = ["generate"]
        if "target" in read_json(args.config)["inputs"]:
            phases.append("evaluate")
        phases += ["report", "verify"]
        for phase in phases:
            subprocess.run(executable + [phase, "--run", str(args.run.resolve())], check=True)


if __name__ == "__main__":
    main()
