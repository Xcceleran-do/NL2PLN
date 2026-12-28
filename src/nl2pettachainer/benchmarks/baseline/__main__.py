"""Run a verified bare baseline without scoring."""

import argparse
from pathlib import Path

from ..inference import FakeBackend, Generation
from ..transformers_backend import TransformersBackend, TransformersConfig
from .runner import run


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m nl2pettachainer.benchmarks.baseline", description=__doc__
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("fake", "transformers"), required=True)
    parser.add_argument("--model")
    parser.add_argument("--revision", help="full model repository commit SHA")
    parser.add_argument("--device", help="cpu, cuda:N, or balanced")
    parser.add_argument("--precision", choices=("float16", "bfloat16", "float32"))
    parser.add_argument("--limit", type=int, help="total prefix length, including completed rows")
    parser.add_argument("--resume", action="store_true")
    defaults = Generation()
    for key in ("max_new_tokens", "seed", "temperature", "top_p", "top_k", "min_p"):
        value = getattr(defaults, key)
        parser.add_argument("--" + key.replace("_", "-"), default=value, type=type(value))
    args = parser.parse_args()
    try:
        model = {key: vars(args)[key] for key in ("model", "revision", "device", "precision")}
        if args.backend == "fake":
            if any(value is not None for value in model.values()):
                parser.error("fake runs cannot specify real model options")
            backend = FakeBackend()
        else:
            backend = TransformersBackend(TransformersConfig(**model, thinking=False))
        generation = Generation(**{k: vars(args)[k] for k in defaults.model_dump() if k != "do_sample"})
        total = run(
            args.root, args.manifest, args.out, backend, generation,
            limit=args.limit, resume=args.resume,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    purpose = "SYNTHETIC VALIDATION ONLY" if backend.synthetic else "unscored"
    print(f"{purpose} | {total} persisted rows")


if __name__ == "__main__":
    main()
