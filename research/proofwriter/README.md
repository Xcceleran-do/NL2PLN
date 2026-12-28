# Private ProofWriter development run

Run these commands from the workspace containing NL2PLN, data and the shared .venv. Use Kaggle CLI with the authorized account. Keep checkpoints and logs outside Git. The tracked notebook defaults to no authorization and five questions. Staging prepares a separate executable copy. The CLI accelerator request and in-notebook CUDA checks both require two T4s. The original runs use engineering revision 4516ec5cbd7916bcf722c8b804908d97d4e5f710.

## Compact signed development checks

The two optional private smoke jobs pin research commit `f99dcc45d0b89c1d5e4d5630e595a3055551a19a`.
Both keep the original generation settings, baseline, token limits, compiler, native search
and classification. Only the augmented arm opts into `--formalization compact-signed-v1`.
This replaces DSPy prompt formatting with a single flat JSON translation. Each F key maps
to one fact, each R key to one rule and Q to the query. For example, a rule may be
`"R1":"sees($x,bo) & !cold(bo) -> !lonely($x)"`. Input keys determine provenance.
The signed draft validator and compiler still check the expanded translation.
Syntax checks cannot establish semantic fidelity. Review the raw translations, bindings,
entity identity and polarity alongside the input before interpreting any answers.

Stage only in an authorized workspace. Each directory must be new.

```bash
umask 077
project=NL2PLN/research/proofwriter
for group in debug validation; do
  python "$project/stage.py" --authorized-private-processing --compact-smoke "$group" --out "M6.1/$group"
done
```

Debug uses the original five development questions in order. Validation uses five development
questions from distinct theories outside the frozen 100. Selection uses the first seed
above 42 satisfying that condition with no stratification. Generation seeds remain 42–46.
Reconstruct the validation manifest locally if needed in a fresh directory.

```bash
.venv/bin/python -m nl2pettachainer.benchmarks --root data/proofwriter/raw/proofwriter-dataset-V2020.12.3 \
  sample --split dev --subset depth-5 --size 5 --stratify none --seed 45 --out M6.1/heldout
```

Each job has its own notebook ID, scratch directory and ZIP. After separate approval,
submit each with `kaggle kernels push -p "M6.1/$group" --accelerator NvidiaTeslaT4`.
For validation, pass `--manifest M6.1/heldout/manifest.json` to the review command below.
Use fresh review directories. COMPLETE for this manifest means five development questions.
Both jobs are diagnostic only and cannot supply pilot checkpoints.

## Original smoke only

Confirm private processing and retention rights before staging. Push only once. Do not resubmit an existing queued or running job.

```bash
umask 077
project=NL2PLN/research/proofwriter
owner=dagmyibabe
smoke="$owner/pln-proofwriter-smoke"
python "$project/stage.py" --authorized-private-processing --out M6/smoke-submit
kaggle kernels push -p M6/smoke-submit --accelerator NvidiaTeslaT4
kaggle kernels status "$smoke"
kaggle kernels logs "$smoke" > M6/smoke.log
```

After completion, use a version-qualified reference for retrieval. Check the actual version printed by push. Review the saved result status, raw replies, validated drafts, native traces, timing and GPU samples. The local command runs M5 in partial mode and checks that any remote report is identical.

```bash
kaggle kernels output "$smoke/1" -p M6/download
.venv/bin/python "$project/review.py" M6/download/pln-smoke.zip \
  --data data/proofwriter --out M6/review
```

## Only after reviewing and approving the five paired rows

Keep the original smoke notebook private and its output unchanged. The pilot stages a separate private notebook with the smoke output attached as a kernel source. It checks the exact reviewed ZIP digest, the engineering and model pins, the frozen data and both runners' resume identities. The approved prefix is retained. Changing the model, code, GPU runtime or settings can prevent resume. Never remove failed rows.

```bash
python "$project/stage.py" --authorized-private-processing \
  --reviewed-smoke M6/download/pln-smoke.zip --out M6/pilot-submit
kaggle kernels push -p M6/pilot-submit --accelerator NvidiaTeslaT4
kaggle kernels status "$owner/pln-proofwriter-pilot"
kaggle kernels output "$owner/pln-proofwriter-pilot" -p M6/pilot-download
.venv/bin/python "$project/review.py" M6/pilot-download/pln-pilot.zip \
  --data data/proofwriter --out M6/pilot-review
```

## Recovery

For a same-session interruption rerun the inference cell with the same private state. For a new session use only a verified private output artifact. For example, if an approved pilot stopped and Kaggle retained its checkpoint, stage a separate recovery job.

```bash
python "$project/stage.py" --authorized-private-processing \
  --restore M6/pilot-download/pln-pilot.zip --source "$owner/pln-proofwriter-pilot" \
  --out M6/pilot-recovery
kaggle kernels push -p M6/pilot-recovery --accelerator NvidiaTeslaT4
```

For an interrupted smoke substitute its ZIP and source slug. Checkpoint ZIPs are refreshed at arm boundaries and on caught failures. A killed or failed session may lose unpublished files. If an artifact is missing, an in-flight call is ambiguous or a run failed during generation, stop for review before submitting again. The baseline cannot recover an unpersisted call. An incomplete augmented journal blocks resampling. A completed smoke proves output retrieval only once downloaded and validated. Pilot attachment is checked again at runtime. The GPU CSV records five-second device-wide samples, which can miss instantaneous peaks.
