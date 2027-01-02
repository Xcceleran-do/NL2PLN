"""Shared inference options for unscored benchmark runs."""

import argparse
from pathlib import Path

from .inference import Generation
from .transformers_backend import TransformersBackend, TransformersConfig


def add_options(parser: argparse.ArgumentParser, synthetic: str, tokens: int) -> None:
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=(synthetic, "transformers"), required=True)
    parser.add_argument("--model")
    parser.add_argument("--revision", help="full model repository commit SHA")
    parser.add_argument("--device", help="cpu, cuda:N, or balanced")
    parser.add_argument("--precision", choices=("float16", "bfloat16", "float32"))
    parser.add_argument("--limit", type=int, help="total prefix length, including completed rows")
    parser.add_argument("--resume", action="store_true")
    defaults = Generation(max_new_tokens=tokens)
    for key in ("max_new_tokens", "seed", "temperature", "top_p", "top_k", "min_p"):
        value = getattr(defaults, key)
        parser.add_argument("--" + key.replace("_", "-"), default=value, type=type(value))


def generation(args: argparse.Namespace) -> Generation:
    return Generation(**{k: vars(args)[k] for k in Generation.model_fields if k != "do_sample"})


def model_backend(args: argparse.Namespace) -> TransformersBackend | None:
    model = {key: vars(args)[key] for key in ("model", "revision", "device", "precision")}
    if args.backend == "transformers":
        return TransformersBackend(TransformersConfig(**model, thinking=False))
    if any(value is not None for value in model.values()):
        raise ValueError("synthetic runs cannot specify real model options")
    return None
