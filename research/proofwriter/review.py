"""Check a private downloaded checkpoint locally and run the unchanged M5 evaluator."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from nl2pettachainer.benchmarks.evaluation.report import evaluate


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def unpack(archive, dest):
    dest.mkdir(parents=True, exist_ok=False)
    with ZipFile(archive) as source:
        for name in source.namelist():
            file = (dest / name).resolve()
            if not file.is_relative_to(dest.resolve()) or file.exists():
                raise ValueError("unsafe or duplicate archive path")
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(source.read(name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, help="verified development manifest for this smoke")
    parser.add_argument("--data", required=True, type=Path)
    args = parser.parse_args()
    saved = args.out / "checkpoint"
    unpack(args.archive, saved)
    print("Archive SHA-256", hashlib.sha256(args.archive.read_bytes()).hexdigest())
    manifest = args.manifest or args.data / "prepared/dev-100/manifest.json"
    if json.loads(manifest.read_text())["source"]["split"] != "dev":
        parser.error("review accepts only development manifests")
    identity = json.loads((saved / "identity.json").read_text())
    if identity["manifest"] != hashlib.sha256(manifest.read_bytes()).hexdigest():
        raise ValueError("downloaded checkpoint references a different manifest")
    stage = "pilot" if (saved / "pilot-status.json").exists() else "smoke"
    target = 100 if stage == "pilot" else 5
    status = json.loads((saved / f"{stage}-status.json").read_text())
    print("Notebook status", status)
    if identity.get("smoke_group"):
        print("Development validation only", identity["smoke_group"])
    if status["limit"] != target:
        raise ValueError("wrong target")
    report = args.out / "local-evaluation"
    arms = ["baseline", "augmented"]
    for name in arms:
        directory = saved / name
        predictions = read_rows(directory / "predictions.jsonl")
        if len(predictions) != target:
            raise ValueError(f"{name} has only {len(predictions)} rows. Keep the checkpoint.")
        config = json.loads((directory / "run.json").read_text())["config"]
        if config["model"]["revision"] != identity["revision"] or config["repository_revision"] != identity["code"]:
            raise ValueError("experiment identity mismatch")
    summary = evaluate(
        args.data / "raw/proofwriter-dataset-V2020.12.3", manifest, saved / arms[0], saved / arms[1],
        report, partial=stage == "smoke", seed=42, repetitions=10000,
    )
    print(summary.read_text())
    remote = saved / f"{stage}-evaluation"
    if remote.exists():
        for file in report.iterdir():
            if file.read_bytes() != (remote / file.name).read_bytes():
                raise ValueError(f"local and remote reports differ in {file.name}")
        print("All local and remote evaluation files agree")
    for i, row in enumerate(read_rows(report / "per-example-results.jsonl"), 1):
        print(i, row["gold"], [(row[arm]["predicted_label"], row[arm]["status"]) for arm in arms])
    results = read_rows(saved / "augmented/predictions.jsonl")
    print("Validated drafts", sum(r["translation"]["draft"] is not None for r in results))
    print("Compiled programs", sum(r["translation"]["program"] is not None for r in results))
    print("Complete native searches", sum(
        bool(r["native"] and not r["native"]["error"] and r["status"] != "incomplete_search")
        for r in results
    ))
    costs = json.loads((report / "costs.json").read_text())
    for name in arms:
        with (saved / f"{stage}-{name}-gpu.csv").open() as stream:
            samples = list(csv.reader(stream))
        print(name, "sampled peak used MiB per GPU", {
            gpu: max(int(s[5]) for s in samples if s[1] == gpu)
            for gpu in sorted({s[1] for s in samples})
        })
        print(name, {key: costs[name]["per_example"][key]["sum"]
                     for key in ("input_tokens", "output_tokens", "model_calls", "model_seconds")})


if __name__ == "__main__":
    main()
