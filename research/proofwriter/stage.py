"""Prepare a private Kaggle CLI folder. Submission is a separate explicit command."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--authorized-private-processing", action="store_true", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compact-smoke", choices=("debug", "validation"))
    mode.add_argument("--compact-v2", action="store_true", help="fresh smoke and gated dev pilot")
    parser.add_argument("--reviewed-smoke", type=Path, help="enable pilot only after smoke review")
    parser.add_argument("--restore", type=Path, help="restore an interrupted smoke or approved pilot")
    parser.add_argument("--source", help="private owner/kernel providing the restore archive")
    args = parser.parse_args()
    if args.reviewed_smoke and args.restore:
        parser.error("choose one checkpoint")
    metadata = json.loads((HERE / "kernel-metadata.json").read_text())
    notebook = json.loads((HERE / metadata["code_file"]).read_text())
    config = notebook["cells"][1]
    code = "".join(config["source"])
    if not metadata["is_private"] or metadata["machine_shape"] != "NvidiaTeslaT4":
        parser.error("expected private T4 notebook")
    code = code.replace("AUTHORIZED = False", "AUTHORIZED = True")
    if args.compact_v2:
        if args.reviewed_smoke or args.restore or args.source:
            parser.error("v2 uses the notebook's reviewed smoke and recovery digest fields")
        code = code.replace("COMPACT_V2 = False", "COMPACT_V2 = True")
        metadata["id"] = metadata["id"].removesuffix("smoke") + "compact-v2-dev"
        metadata["title"] = "PLN ProofWriter Compact V2 Dev"
        notebook["cells"][0]["source"] = [
            "# Private development · compact v2\n",
            "Run All first executes five fresh development questions. Download the completed "
            "smoke ZIP and review the translations and native traces. Only after approval, "
            "paste its final SHA-256 into REVIEWED_SMOKE_SHA256 and Run All for the separate "
            "100-question development pilot. Keep the reviewed ZIP in working storage or "
            "attach it privately. Leave RESTORE_SHA256 blank except for interruption recovery.",
        ]
    if args.compact_smoke:
        if args.reviewed_smoke or (args.restore and not args.source):
            parser.error("compact smoke accepts only a matching --restore and --source")
        code = code.replace('COMPACT_SMOKE = ""', f'COMPACT_SMOKE = "{args.compact_smoke}"')
        metadata["id"] = metadata["id"].removesuffix("smoke") + "compact-v1-" + args.compact_smoke
        metadata["title"] = "PLN ProofWriter Compact V1 " + args.compact_smoke.title()
    archive = args.reviewed_smoke or args.restore
    if archive:
        with ZipFile(archive) as z:
            if json.loads(z.read("identity.json")).get("smoke_group") != args.compact_smoke:
                parser.error("wrong smoke group for this checkpoint")
            state = json.loads(z.read("smoke-status.json"))
            recovering_pilot = "pilot-status.json" in z.namelist()
            if recovering_pilot and args.compact_smoke:
                parser.error("compact runs cannot resume a pilot")
            if recovering_pilot and not args.source:
                parser.error("supply the interrupted private pilot notebook with --source")
            if recovering_pilot and args.reviewed_smoke:
                parser.error("use --restore for interrupted pilot checkpoints")
            if args.reviewed_smoke or recovering_pilot:
                info = json.loads(z.read("smoke-evaluation/metrics.json"))["evaluation"]
                if state["status"] != "complete" or info["synthetic"] or info["evaluated"] != 5:
                    parser.error("pilot requires a complete, real smoke evaluation")
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        code = code.replace('RESTORE_SHA256 = ""', f'RESTORE_SHA256 = "{digest}"')
        metadata["kernel_sources"] = [args.source or metadata["id"]]
        suffix = "pilot" if args.reviewed_smoke else "recovery"
        if recovering_pilot:
            suffix = "pilot-recovery"
        if args.compact_smoke:
            metadata["id"] += "-recovery"
            metadata["title"] += " Recovery"
        else:
            metadata["id"] = metadata["id"].removesuffix("smoke") + suffix
            metadata["title"] = "PLN ProofWriter " + suffix.replace("-", " ").title()
        if args.reviewed_smoke or recovering_pilot:
            code = code.replace("PILOT = False", "PILOT = True")
    config["source"] = code.splitlines(keepends=True)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, obj in [(metadata["code_file"], notebook), ("kernel-metadata.json", metadata)]:
        (args.out / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")
    print(metadata["id"], metadata["machine_shape"], "private", args.out)


if __name__ == "__main__":
    main()
