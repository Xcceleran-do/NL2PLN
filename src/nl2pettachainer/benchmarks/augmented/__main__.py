"""Formalize a verified sample and query native PLN without scoring."""

import argparse
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from typing import get_args

from ..cli import add_options, generation, model_backend
from .formalization import PROMPT_VERSION, VERSIONS, FixtureBackend
from .native import Search
from .policy import Policy
from .runner import Options, run


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m nl2pettachainer.benchmarks.augmented", description=__doc__,
    )
    add_options(parser, "fixture", 4096)
    parser.add_argument("--formalization", choices=VERSIONS, default=PROMPT_VERSION)
    parser.add_argument("--responses", type=Path, help="synthetic chat digest to response JSON map")
    parser.add_argument("--policy", choices=get_args(Policy), default=Options().policy)
    parser.add_argument("--steps", type=int, default=Search().steps)
    parser.add_argument("--confirm-steps", type=int, default=Search().confirm_steps)
    parser.add_argument("--timeout-seconds", type=float, default=Search().timeout_seconds)
    args = parser.parse_args()
    if (args.backend == "fixture") != (args.responses is not None):
        parser.error("--responses is required exclusively for --backend fixture")
    try:
        backend = model_backend(args)
        if args.backend == "fixture":
            backend = FixtureBackend(args.responses)
        search = Search(
            steps=args.steps, confirm_steps=args.confirm_steps, timeout_seconds=args.timeout_seconds,
        )
        total = run(
            args.root, args.manifest, args.out, backend, generation(args),
            options=Options(search=search, policy=args.policy), prompt_version=args.formalization,
            limit=args.limit, resume=args.resume,
        )
    except (ValueError, OSError, RuntimeError, PackageNotFoundError) as exc:
        parser.error(str(exc))
    purpose = "SYNTHETIC VALIDATION ONLY" if backend.synthetic else "unscored"
    print(f"{purpose} | {total} persisted rows")


if __name__ == "__main__":
    main()
