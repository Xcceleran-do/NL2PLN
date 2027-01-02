# Bare language model baseline

This runner records one unscored chat completion per selected ProofWriter
question. It performs no translation, proof search, answer correction or
accuracy analysis. Use a Linux Git checkout with an editable installation
so the runner can record the repository revision and lock the output.

## Model boundary and prompt

[The runner](../src/nl2pettachainer/benchmarks/baseline/runner.py) verifies the
[M2 manifest](proofwriter.md) and resolves its ordered examples. It gives only
`ModelInput` to the [prompt builder](../src/nl2pettachainer/benchmarks/baseline/prompt.py).
Only original context and question are interpolated. The backend receives
two messages and generation settings. It never receives an example, ID,
manifest, label, proof, logical representation, strategy or depth.
Each call starts a new conversation.

System message for `owa-v1`

```text
Use only the supplied premises. Do not use external world knowledge.
True means the proposition follows from the premises.
False means its negation follows from the premises.
Unknown means neither the proposition nor its negation follows from the premises.
Return exactly one of True, False or Unknown. Do not explain your answer.
```

User template

```text
Premises
{context}

Proposition
{question}
```

Neither template has a trailing newline. The prompt hash covers their UTF-8
bytes separated by one NUL. Bump the version when changing the contract.

### Output grammar

Accept only a clean `eos` or `stop` finish and a case-sensitive full match of
`True`, `False` or `Unknown` after Python `str.strip()`. Keep the original raw
text. No substring matching, punctuation removal, explanation stripping or retries.

| Status | Interpretation |
| --- | --- |
| ok | Exactly one valid answer |
| backend_error | Generation raised an exception |
| thinking | A generated opening or closing think marker, even if truncated |
| truncated | Output reached the token limit without EOS, even for a valid-looking label |
| unfinished | Other unconfirmed termination |
| empty | No non-whitespace content |
| invalid | Any other text, including multiple answers |

Only `ok` has a non-null prediction. Unknown is a successful answer.
Generated think markers take priority over finish-status checks. The raw
finish reason remains available separately.

## Providers

[The inference protocol](../src/nl2pettachainer/benchmarks/inference.py)
defines provider identity, frozen configuration, `initialize()` for runtime
metadata and `generate(Chat, Generation)` for one completion. `invoke` times
the call and records errors. The production DSPy backend has a different
translation contract and is never invoked. The fake provider always returns
a synthetic Unknown, with null token counts. It cannot serve as evidence of
model quality.

[TransformersBackend](../src/nl2pettachainer/benchmarks/transformers_backend.py)
imports Torch, Accelerate and Transformers only during initialization.
It requires a Hub causal model, full 40-character revision, safetensors,
an explicit device (`cpu`, `cuda:N` or `balanced`) and parameter precision
(`float16`, `bfloat16` or `float32`). Pin the tokenizer and model together.
The backend checks the resolved commit, evaluation mode, parameter types
and actual devices. It refuses quantization, unexpected offload or a missing
thinking switch. Balanced placement requires multiple CUDA GPUs. Native BF16
support is checked on each requested GPU.

The baseline fixes `enable_thinking=False` in `apply_chat_template` with
`add_generation_prompt=True` and checks that toggling the flag changes the
rendered probe. A compatible template must implement this convention.
For [Qwen3](https://huggingface.co/Qwen/Qwen3-8B), the disabled template
ends in an empty thinking block in the **input**. This controls the response
format and does not establish an absence of internal reasoning.

The rendered prompt is tokenized once with `add_special_tokens=False`.
The provider uses `eval()` and `torch.inference_mode()`. It decodes only the
suffix following the input tokens and removes only a terminal EOS ID.
Other generated special tokens remain visible. Output token counts include
the terminal EOS. Input counts include template tokens. Wall time includes
rendering, tokenization, generation, transfer back to the host and decoding.
It excludes initialization, scoring and file writes.

## CLI

Run from the workspace root with the shared development installation.
This example uses the real development manifest and synthetic inference only.

```bash
data=data/proofwriter
common=(--root "$data/raw/proofwriter-dataset-V2020.12.3"
        --manifest "$data/prepared/dev-100/manifest.json")
runner=(.venv/bin/python -m nl2pettachainer.benchmarks.baseline)
"${runner[@]}" "${common[@]}" --backend fake --out M3/example-synthetic --limit 2
"${runner[@]}" "${common[@]}" --backend fake --out M3/example-synthetic --limit 3 --resume
```

The model command below is for a separately prepared GPU environment.
Set `MODEL_ID`, `MODEL_REVISION` and a private writable `RUN_DIR`.
Use the GPU environment's Python for the runner.

```bash
python -m nl2pettachainer.benchmarks.baseline "${common[@]}" \
  --backend transformers --model "$MODEL_ID" --revision "$MODEL_REVISION" \
  --device balanced --precision float16 --max-new-tokens 16 --seed 42 \
  --temperature 0.7 --top-p 0.8 --top-k 20 --min-p 0 --limit 3 --out "$RUN_DIR"
```

Sampling is enabled. The CLI requires an explicit backend. No provider or
precision fallback is available. The seed is the base seed plus the zero-based
manifest position modulo 2³². Seeding each call separately makes resumption
independent of earlier draws. GPU kernels, software versions and hardware can
still affect results. No batching or shared conversation history is used.

## Artifacts and recovery

- `run.json` contains `config` with schema, backend, synthetic flag, model
  settings, generation settings, prompt version and SHA-256, manifest SHA-256,
  Git revision, benchmark source hash, Python, Pydantic and platform.
  `runtime` records backend versions, model revision, chat-template hash,
  EOS IDs, CUDA details, GPU inventory and actual device map when applicable.
  `sessions` records start time, offset, requested total, initialization
  seconds and any initialization failure. Initialization can include downloads.
- `predictions.jsonl` contains one row per completed attempt. Keys are
  `example_id`, `config_sha256`, `synthetic`, `seed`, `attempts`, `status`,
  `predicted_label` and `inference`. The latter contains `seconds`, a nullable
  `completion` with `raw`, `input_tokens`, `output_tokens`, `finish_reason`,
  and a nullable `error` with `type` and `message`. Gold labels are absent.
  Treat raw text, errors and IDs as private evaluation artifacts.

Fresh runs require a new directory. Each row is flushed and synced before
progress is reported to stderr. Invalid completions are retained once.
A generation exception saves a failure row and stops the process. Explicit
resume skips that row. Initialization failures save diagnostics without
consuming a question. Correct the cause before continuing.

Supply the same arguments plus `--resume`. The optional limit is a total prefix
length and can increase. Omitting it requests the whole manifest. Resume
checks the exact configuration and ordered prefix, including seeds and
parser results. Duplicates, modified settings, changed source or manifest,
and incompatible runtime metadata prevent mixed runs. A completed prefix
requires no model initialization. A valid last row missing only a newline is
retained. An undecodable final fragment without a newline is preserved in a
separate `.partial` file before truncation. Corrupt complete lines fail.
An interruption before a complete row reaches disk can require a new call
for that position. No previously persisted answer is retried.

## Private Kaggle execution

1. Check current [Kaggle notebook resources](https://www.kaggle.com/docs/notebooks)
   and GPU availability with `nvidia-smi`. Keep the notebook and outputs private.
   Confirm permissions for third-party processing of the dataset. The dataset
   license remains unverified. Never publish samples, source data or predictions.
2. Use a pinned Git checkout outside the output directory. Install it editable
   with `python -m pip install --no-deps -e ./NL2PLN` in an isolated GPU
   environment. The benchmark-only path needs Pydantic 2.10–2.x. Keep the
   image's compatible CUDA-enabled Torch (target 2.6 or later). Suggested
   optional pins are `transformers==4.55.4` and `accelerate==1.10.1`.
   These versions require GPU validation. Keep model caches on temporary disk.
3. With permission, mount the matching source split, frozen manifest and
   inputs privately. Alternatively fetch the verified original in temporary
   storage, regenerate using [the preparation guide](proofwriter.md), and
   require byte-identical checksums before use. Never sample anew per arm.
4. Use a short development-only smoke run first. Check raw output, stop
   reasons, token counts, device map, memory, timing and thinking behavior.
   Preserve the same model pin, precision and sampling settings across arms.
   Quantization changes the experiment and requires separate validation.
5. Write only run artifacts under `/kaggle/working`. Save private checkpoints
   before session expiry. For a new session, copy the previous run directory
   into writable storage and use `--resume`. A local sync cannot guarantee
   persistence after a Kaggle session disappears.

## Offline tests

From `NL2PLN/` with the [temporary pytest overlay](native-pln.md#run-the-tests),
run `../.venv/bin/python -m pytest -q tests/test_baseline*.py tests/test_benchmark_inference.py`.
Mocks check API calls and failure paths. These tests do not execute GPU kernels,
load model weights or establish model accuracy.
