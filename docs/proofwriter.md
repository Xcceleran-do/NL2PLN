# Preparing ProofWriter benchmarks

Use the Allen Institute for AI [ProofWriter release](https://allenai.org/data/proofwriter)
V2020.12.3. Cite Oyvind Tafjord, Bhavana Dalvi and Peter Clark (2021),
[ProofWriter: Generating Implications, Proofs, and Abductive Statements over Natural Language](https://aclanthology.org/2021.findings-acl.317/),
Findings of ACL-IJCNLP, pp. 3621–3634. The download redirects to a ZIP.
Neither the archive nor its README provides an explicit dataset license.
Verify reuse rights separately before redistribution. Keep the raw and
prepared data outside the repository.

## Download and verify

Run the Bash blocks from the workspace containing `NL2PLN/` and the shared
`.venv/` with NL2PLN installed. The adapter needs only Python and the project's
existing Pydantic dependency. Allow 4 GB free for the ZIP and extracted files.
The SHA-256 below was measured on the original 214,185,889-byte S3 object.

```bash
set -e
data=data/proofwriter
raw="$data/raw"
release=proofwriter-dataset-V2020.12.3
root="$raw/$release"
archive="$root.zip"
mkdir -p "$raw" "$data/prepared"
df -h "$raw"
if [ ! -f "$archive" ]; then
  curl -fSL --retry 3 -o "$archive.part" \
    "https://aristo-data-public.s3-us-west-2.amazonaws.com/proofwriter/$release.zip"
  mv "$archive.part" "$archive"
fi
echo "bbc5694901e8306d0bd659aa1ad53ccfd02c201864f4b320ffa3777827d1fc26  $archive" | sha256sum -c -
if [ ! -e "$root" ]; then
  .venv/bin/python -m zipfile -t "$archive"
  .venv/bin/python -m zipfile -e "$archive" "$raw"
  (cd "$raw" && sha256sum "$release.zip" "$release/README.md" "$release"/*/*/*.jsonl > SHA256SUMS)
fi
(cd "$raw" && sha256sum -c SHA256SUMS)
```

Use a clean destination. If a previous extraction is incomplete or its
inventory is missing, verify a fresh extraction in a separate directory.
Never replace a failed download with a different dataset under the same name.

## Which files to use

The extracted README documents `{OWA,CWA}/<subset>/meta-<split>.jsonl`.
The adapter reads the **synthetic OWA main task** for `depth-0`, `depth-1`,
`depth-2`, `depth-3` and `depth-5`. Each has train, dev and test splits.
Use depth-5 alone for coverage of proofs from zero through five steps.
The extended subsets reuse data. NatLang, birds-electricity, staged inference
(`meta-stage-*`) and missing-fact abduction (`meta-abduct-*`) have separate
purposes and are outside this adapter.

Each line is one theory. Its `id` scopes question keys such as `Q1`.
`theory` holds the original context, and `triples` and `rules` contain ordered
text and logical representations. Attribute facts use `is`, and relational
facts connect two arguments. Negative facts and rule heads use `-`.
Negative conditions use `~`, interpreted as explicit negation in OWA and
negation as failure in CWA.

In OWA, JSON `true` means the statement is proven and `false` means its
negation is proven. The exact string `"Unknown"` denotes insufficient evidence
for either polarity. CWA makes closed-world assumptions and uses two labels.
For proven or refuted questions, `QDep` gives proof depth. For Unknown it can
describe a failed search. The adapter retains this raw value and reports
proof depth as `None` (`NA` in counts). `maxD` describes the theory and can
exceed the deepest selected question. Counts by theory depth are weighted
by questions. `unique_theories` counts distinct theory IDs.

## Local CLI

```bash
pw=(.venv/bin/python -m nl2pettachainer.benchmarks --root "$root")
"${pw[@]}" inspect --split dev
"${pw[@]}" validate --split train --subset depth-5
"${pw[@]}" stats --split dev
"${pw[@]}" sample --split dev --size 100 --seed 42 --stratify joint --out "$data/prepared/dev-100"
"${pw[@]}" sample --split test --size 1000 --seed 42 --stratify joint --out "$data/prepared/test-1000"
"${pw[@]}" verify "$data/prepared/dev-100/manifest.json"
"${pw[@]}" verify "$data/prepared/test-1000/manifest.json"
```

`inspect` shows the first safe input. `validate` and `stats` exhaust the split.
Sampling requires a new output directory. To check reproducibility, repeat
the command with a different destination and compare both files with `cmp`.
Use dev for development and reserve test for final evaluation.

## Sampling and replay

The default seed is 42. Filters such as `--labels True False --depths 2 3`
intersect before sampling. A numeric depth filter excludes Unknown.
`--stratify joint` sets proportional quotas by label and meaningful proof
depth, with one Unknown group. Alternatives are `label`, `depth` and `none`.
Proportional allocation approximates the eligible distribution and may omit
small strata. It does not force equal label counts.

The sampler floors each exact quota and awards remaining seats in order
of decreasing remainder. Ties use ascending SHA-256 of UTF-8 `seed:group`.
Within each group it takes the lowest SHA-256 ranks of `seed:example_id`
without replacement, then orders the combined selection by rank. Insufficient
population raises an error. The sampler stores ranks and IDs, then streams
the source again to retain only selected examples.

Each directory contains `manifest.json` with ordered IDs, algorithm, filters,
seed, source identity, counts and SHA-256 digests, plus `inputs.jsonl` in
matching order. The manifest is evaluation-only. Each pipeline must load
the **same manifest**. Verification checks the source, selection, order,
metadata and input bytes. A changed release or algorithm requires separate
artifacts.

## Python boundary

[proofwriter.py](../src/nl2pettachainer/benchmarks/proofwriter.py) validates
UTF-8 JSONL and detects duplicate keys, repeated theory IDs, inconsistent
counts and context mismatches. It preserves text and original annotations.
Proof syntax and logical soundness are outside schema validation.

```python
from pathlib import Path

from nl2pettachainer.benchmarks.proofwriter import Source, load_examples, statistics
from nl2pettachainer.benchmarks.sampling import load_manifest

root = Path("data/proofwriter/raw/proofwriter-dataset-V2020.12.3")
print(statistics(load_examples(root, Source("dev"))))
examples = load_manifest(root, Path("data/proofwriter/prepared/dev-100/manifest.json"))
model_inputs = [example.inputs for example in examples]
```

Pass only `ModelInput` to the baseline or formalizer. Use the original
`context` or the separate `facts` and `rules`, plus `question`. Keep IDs,
labels, depths, raw representations, strategies, proofs and intermediate
conclusions in the evaluator. Even question numbers and original order can
correlate with the answer. Run each question independently. Questions may
share a theory, and identical wording can occur in unrelated theories.

## Tests

With pytest 9 available, run from `NL2PLN/`.

```bash
../.venv/bin/python -m pytest -q tests/test_proofwriter*.py
```

The fixtures are synthetic and require no network or dataset. For the shared
environment use the [temporary pytest overlay](native-pln.md#run-the-tests)
and its full-suite command. No model or service is invoked by the data CLI.
