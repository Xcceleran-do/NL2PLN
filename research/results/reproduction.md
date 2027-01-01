# Reproducing the independent evaluation

Use the [M7 notebook](../proofwriter/final/proofwriter-final.ipynb) for the final protocol. The development notebook and the general benchmark examples use other settings. The notebook checks out the execution revision below. A source ZIP alone has no Git history for the runner to record.

## Check the release without running inference

From the repository root, verify the files and review the [report](report.md), [metrics](metrics.json) and [paired comparison](comparison.json). No GPU, dataset or credentials are needed.

```bash
(cd research/results && sha256sum -c SHA256SUMS)
```

The published files contain aggregate results. The original private records are necessary for an independent rescore of the exact run. Generating new predictions is a replication and can yield different outputs.

## Frozen protocol

| Component | Recorded setting |
|---|---|
| NL2PLN | [5e7540e4cdfa71870c12b153231c6eb2a36c24af](https://github.com/dag12y/NL2PLN/tree/5e7540e4cdfa71870c12b153231c6eb2a36c24af) |
| PeTTaChainer | [d8c2d7789969d5b1d220a0b98459a511c96ed6c6](https://github.com/Xcceleran-do/PeTTaChainer/tree/d8c2d7789969d5b1d220a0b98459a511c96ed6c6) |
| PeTTa | [e038e4dbb587e48fdb9d14990966108d38fde0b3](https://github.com/trueagi-io/PeTTa/tree/e038e4dbb587e48fdb9d14990966108d38fde0b3) |
| Model | [Qwen/Qwen3-8B at b968826d9c46dd6066d109eabc6255188de91218](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) |
| Hardware | Two Tesla T4 GPUs, 15 GiB each, balanced placement, FP16, CUDA 12.4 |
| Runtime | Python 3.12.3, SWI-Prolog 11.0.0, Janus-SWI 1.5.2, DSPy 3.0.4, Pydantic 2.12.5 |
| Inference | Torch 2.6.0+cu124, Transformers 4.55.4, Accelerate 1.10.1, thinking disabled via the chat template |
| Sampling | Temperature 0.7, top-p 0.8, top-k 20, min-p 0, seed 42 plus zero-based position |
| Bare | `owa-v1`, 16 generated tokens maximum |
| Augmented | `compact-signed-v2`, 4,096 generated tokens maximum, signed compiler and native PeTTa PLN |
| Search | Fresh process per question, query and complement at 200 steps, repeat at 400 only on empty results, 60 seconds per worker |
| Scoring | `bounded-owa-v2` primary, `abstain-v2` sensitivity, 10,000 resamples and seed 42 |

Each arm was allowed one model call per example. No retries, repairs, quantization or fallback solver. The evaluator joined labels after inference. The notebook checks both configuration dictionaries against the pilot with only the manifest digest changed. Its environment checks are strict. A changed GPU allocation or Python version may stop execution. Record such a change as a deviation before continuing.

### What changed during development

The first five-question development check used NL2PLN's DSPy signature and `JSONAdapter` to format a nested typed draft for the shared Transformers backend. We did not run the full DSPy prediction and repair workflow. Under the one-call limit, Qwen generated 16,590 tokens and no valid programs. Failures included extra rule fields, unsupported arguments and incomplete JSON. On the same five questions, the first compact format produced five valid programs in 1,187 generated tokens. These small development checks motivated the change. They do not establish a general performance difference between frameworks.

The final [compact-signed-v2 format](../../src/nl2pettachainer/benchmarks/augmented/compact.py) asks for one signed expression per input key. Version 2 clarified variable binding and argument order and added collision checks for multiword names. The [formalization step](../../src/nl2pettachainer/benchmarks/augmented/formalization.py) expands the expressions into signed extensions of NL2PLN's typed drafts. It reuses `TranslateRequest`, production term models, source mapping validation, contract checks and the deterministic compiler. The benchmark compiles the query and its complement for native PeTTaChainer. The production DSPy backend remains available outside this condition.

### What the comparison measures

The direct model received the original context and proposition. The translator received the same natural-language material split into numbered facts (`F`), rules (`R`) and a query (`Q`). These keys reveal sentence boundaries and roles. Neither arm received gold labels, logical representations or proofs. A direct-answer control with the same split would help measure the value of that structure.

The 16-token and 4,096-token limits also gave the arms different computational budgets. Across 1,000 calls per arm, the baseline generated 2,000 tokens and the augmented arm generated 235,919, followed by native execution. The [reported gain](report.md#paired-results) compares complete systems. It cannot isolate the contribution of PLN.

## Data and privacy

The source is AI2 [ProofWriter](https://allenai.org/data/proofwriter) V2020.12.3, OWA depth-5 test split. Cite Tafjord, Dalvi and Clark (2021), [ProofWriter](https://aclanthology.org/2021.findings-acl.317/). No explicit dataset redistribution grant was verified in the release. Obtain independent authorization for access, third-party processing and private retention before running. Keep the dataset, prepared inputs, manifest, per-question results and logs private. **Kaggle logs contain compressed prediction data.** Never commit them or publish an executed notebook.

The notebook verifies the official ZIP, extracts only the test member and recreates the original ordered manifest using seed 42, proportional joint stratification by label and successful proof depth, and sampling without replacement. Unknown questions form their own stratum. The expected SHA-256 values are below.

| Artifact | SHA-256 |
|---|---|
| AI2 release ZIP | `bbc5694901e8306d0bd659aa1ad53ccfd02c201864f4b320ffa3777827d1fc26` |
| OWA/depth-5/meta-test.jsonl | `c09fad796aaf546d6fcbfc77ecf91f935ffed3c936c2b0e96f4aa57211fad842` |
| Test manifest | `5a8e8eb796b82292fe767068c1d9c7243510fec324aa775d42e1edddfe26b530` |
| Model inputs | `88961a812c328db618e52ceef2311f99e5cbbd64cb7a83e2abf51dfe3aab3978` |

## Replicate in a new private session

The original job used Kaggle CLI 2.2.5 and ran for about seven hours excluding queue time. Check quota, access to the pinned repositories and model, and availability of two T4s. Use an authenticated CLI. No API key belongs in the notebook.

From the repository root, copy the template outside Git. Replace `YOUR_USERNAME` in the copied metadata with the authorized Kaggle account. Choose a unique notebook slug and matching title. Keep `is_private` true. Set `AUTHORIZED = True` only in the private notebook copy after verifying permission. Leave `RESTORE_SHA256` empty for a new run. The published template contains no cell output.

```bash
umask 077
run=$(mktemp -d)
cp research/proofwriter/final/{kernel-metadata.json,proofwriter-final.ipynb} "$run/"
printf '%s\n' "$run"
kaggle quota
```

After the edits, the push command starts a real GPU run. It downloads weights remotely, installs dependencies, verifies the runtime and sample, runs both arms sequentially and evaluates all 1,000 pairs.

```bash
ref=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "$run/kernel-metadata.json")
kaggle kernels push -p "$run" --accelerator NvidiaTeslaT4
kaggle kernels status "$ref"
```

After completion, download the outputs privately. Compare the digest with the **last complete** archive digest in the private log. A fresh run will have its own digest due to timestamps and measurements.

```bash
kaggle kernels output "$ref" -p "$run/download"
kaggle kernels logs "$ref" > "$run/session.log"
sha256sum "$run/download/pln-final-compact-v2.zip"
```

For an interruption, use only a verified private checkpoint from the same experiment. Attach the previous notebook output privately to a new session, supply its digest in `RESTORE_SHA256` and preserve the same configuration. Check the last completed row and call journal before proceeding. Stop if a call may have completed without a recoverable record. Do not regenerate missing tails blindly.

**Original M7 recovery limitation.** The runner first writes a call identity and later replaces it with the inference or error. In the original session the notebook streamed all 1,000 augmented journals at the identity-only stage. The final ZIP contained all 1,000 completed journals, each matching its prediction. Both prediction streams were recoverable from the private log. Reconstructing inference from a saved row would leave a gap if the session stopped after generation but before row persistence. M7 finished without resuming.

The revised notebook waits for a terminal outcome and emits the same snapshot it inspected, once per session. A crash before the next poll can still leave an uncertain call. The log is a secondary recovery aid. The verified checkpoint remains the primary record.

## Rescore a complete private run

Use the [data instructions](../../docs/proofwriter.md#download-and-verify) to acquire the original release locally when authorized. The commands below assume an activated environment with the [project installed](../../docs/native-pln.md#shared-environment), a fresh private output directory, and a trusted, verified archive from the preceding step. Run from the repository root. Adjust `root` to the extracted release directory. For an existing private run, set `run` to its parent containing `download/`.

```bash
set -e
root=../data/proofwriter/raw/proofwriter-dataset-V2020.12.3
python -m zipfile -t "$run/download/pln-final-compact-v2.zip"
python -m zipfile -e "$run/download/pln-final-compact-v2.zip" "$run/checkpoint"
python -m nl2pettachainer.benchmarks --root "$root" sample \
  --split test --subset depth-5 --size 1000 --stratify joint --seed 42 --out "$run/sample"
python -m nl2pettachainer.benchmarks --root "$root" verify "$run/sample/manifest.json"
sha256sum "$run/sample/manifest.json" "$run/sample/inputs.jsonl"
```

Confirm the hashes above before scoring. Use the full evaluation mode. These commands read saved predictions without starting a model or reasoning engine.

```bash
python -m nl2pettachainer.benchmarks.evaluation \
  --root "$root" --manifest "$run/sample/manifest.json" \
  --baseline "$run/checkpoint/baseline" --augmented "$run/checkpoint/augmented" \
  --out "$run/local-evaluation" --seed 42 --repetitions 10000
diff -qr "$run/checkpoint/final-evaluation" "$run/local-evaluation"
python research/proofwriter/final/summarize.py \
  --source "$root/OWA/depth-5/meta-test.jsonl" --checkpoint "$run/checkpoint" \
  --evaluation "$run/local-evaluation" --out "$run/proof-structure.csv" > "$run/audit-counts.json"
cat "$run/audit-counts.json"
```

The [analysis plan](analysis-plan.md) defines fact reuse per proof. The [summary script](../proofwriter/final/summarize.py) checks both proof annotations and compares draft structure to reference slots after evaluation. It expects the full frozen test sample and recorded categories. It stops on unexpected failure types. The script emits aggregates only. See the [results index](README.md) for group definitions.

For the original records, the JSON summary counts 102 drafts with slot differences and 14 with inconsistent predicate naming. Three appear in both counts, giving 113 distinct flagged drafts and 861 clean drafts. The 26 invalid drafts are separate. The 119 differing slots comprise 16 facts, 102 rules and one query. This structural screen can flag alternative representations and cannot certify semantic equivalence.

The original private archive digest was `f273d3f1e55dcd9216db5b5bb00e844bc10d29b1cfe5b6b4604fe110ab434c13`. All 12 evaluation files agreed between Kaggle and local scoring. Replaying the exact records and repeating stochastic generation are different checks. Sampling seeds alone cannot guarantee identical new outputs.
