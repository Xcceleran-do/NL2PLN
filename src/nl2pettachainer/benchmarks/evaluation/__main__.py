"""Evaluate an aligned baseline and native PLN run without inference."""

import argparse
from pathlib import Path

from .report import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "manifest", "baseline", "augmented", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42, help="resampling seed")
    parser.add_argument("--repetitions", type=int, default=10_000)
    parser.add_argument("--synthetic", action="store_true", help="require two synthetic runs")
    parser.add_argument("--partial", action="store_true", help="allow equal incomplete dev prefixes")
    args = parser.parse_args()
    try:
        path = evaluate(
            args.root, args.manifest, args.baseline, args.augmented, args.out,
            seed=args.seed, repetitions=args.repetitions, synthetic=args.synthetic, partial=args.partial,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(path.read_text(encoding="utf-8").splitlines()[0])
    print(path)


if __name__ == "__main__":
    main()
