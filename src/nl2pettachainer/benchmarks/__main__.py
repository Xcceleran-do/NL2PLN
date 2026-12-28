"""Local ProofWriter data CLI."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .proofwriter import LABELS, SPLITS, SUBSETS, Source, load_examples, statistics
from .sampling import STRATA, Sampling, export_sample, load_manifest


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m nl2pettachainer.benchmarks", description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="extracted ProofWriter directory")
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="reload a saved manifest and check its inputs")
    verify.add_argument("manifest", type=Path)
    for name, help_text in (
        ("inspect", "show the first model input"),
        ("validate", "validate a complete synthetic OWA split"),
        ("stats", "count theories, labels and depths"),
        ("sample", "write a new manifest and model inputs"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--split", choices=SPLITS, required=True)
        command.add_argument("--subset", choices=SUBSETS, default="depth-5")
        if name == "sample":
            command.add_argument("--size", type=int, required=True)
            command.add_argument("--seed", type=int, default=42)
            command.add_argument("--labels", nargs="+", choices=LABELS, default=[])
            command.add_argument("--depths", nargs="+", type=int, default=[])
            command.add_argument("--stratify", choices=STRATA, default="joint")
            command.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    try:
        if args.command == "verify":
            result = statistics(load_manifest(args.root, args.manifest))
        else:
            source = Source(args.split, args.subset)
            examples = load_examples(args.root, source)
            if args.command == "inspect":
                result = asdict(next(examples).inputs)
            elif args.command == "validate":
                result = {"validated": sum(1 for _ in examples)}
            elif args.command == "stats":
                result = statistics(examples)
            else:
                config = Sampling(
                    size=args.size, seed=args.seed, labels=args.labels,
                    depths=args.depths, stratify=args.stratify,
                )
                manifest = export_sample(args.root, source, config, args.out)
                result = {k: v for k, v in manifest.items() if k != "ids"}
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
