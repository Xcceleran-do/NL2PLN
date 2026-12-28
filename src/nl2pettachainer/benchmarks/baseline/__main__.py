"""Run a verified bare baseline without scoring."""

import argparse

from ..cli import add_options, generation, model_backend
from ..inference import FakeBackend
from .runner import run


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m nl2pettachainer.benchmarks.baseline", description=__doc__
    )
    add_options(parser, "fake", 16)
    args = parser.parse_args()
    try:
        backend = model_backend(args)
        if args.backend == "fake":
            backend = FakeBackend()
        total = run(
            args.root, args.manifest, args.out, backend, generation(args),
            limit=args.limit, resume=args.resume,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    purpose = "SYNTHETIC VALIDATION ONLY" if backend.synthetic else "unscored"
    print(f"{purpose} | {total} persisted rows")


if __name__ == "__main__":
    main()
