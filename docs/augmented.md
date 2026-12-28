# Native PLN benchmark

This unscored benchmark sends the natural-language premises and proposition through the production translation signature and compiler, then runs the resulting program in native PeTTaChainer. It shares model loading, sampling settings, the ordered manifest and the persistence protocol with the [bare baseline](baseline.md). It never calls the Python Horn solver.

## Requirements and usage

Start with the [shared native environment](native-pln.md) and a [verified local sample](proofwriter.md). Use editable Git checkouts for both packages. The runner records both revisions and requires a working SWI-Prolog executable. Run from NL2PLN with the environment activated. Keep all output directories outside Git. Example shell variables point to a private development sample.

```sh
data=../data/proofwriter
root="$data/raw/proofwriter-dataset-V2020.12.3"
manifest="$data/prepared/dev-100/manifest.json"
export LITELLM_LOCAL_MODEL_COST_MAP=True
python -m nl2pettachainer.benchmarks.augmented --help
```

For synthetic validation, supply a local JSON map from the SHA-256 of the formatted system message, a NUL byte and the user message (UTF-8) to a **string** containing a hand-authored JSON completion. Use the helpers in [formalization.py](../src/nl2pettachainer/benchmarks/augmented/formalization.py) to compute keys with `chat_digest(format_request(request_for(inputs)))`. Keep fixtures private and separate. A missing key is an error. Fixture rows carry `synthetic=true` and lack tokenizer counts.

```sh
python -m nl2pettachainer.benchmarks.augmented \
  --root "$root" --manifest "$manifest" --out ../synthetic-check \
  --backend fixture --responses ../fixtures.json --limit 1
```

For authorized GPU use, install the optional Transformers stack in a separate compatible environment. Set MODEL, REVISION (40 hex digits), DEVICE, PRECISION and OUT explicitly. Use the exact same checkout, source, manifest and provider settings for both conditions. The two CLI commands have different prompt and output contracts.

```sh
python -m nl2pettachainer.benchmarks.augmented \
  --root "$root" --manifest "$manifest" --out "$OUT" \
  --backend transformers --model "$MODEL" --revision "$REVISION" \
  --device "$DEVICE" --precision "$PRECISION" \
  --seed 42 --temperature 0.7 --top-p 0.8 --top-k 20 --min-p 0 \
  --max-new-tokens 4096 --steps 200 --confirm-steps 400 \
  --timeout-seconds 60 --policy bounded-owa-v1 --limit 2
```

## Translation boundary

1. The shared [executor](../src/nl2pettachainer/benchmarks/execution.py) verifies the M2 manifest and source, then passes only `ModelInput` to the pipeline. Facts followed by rules reconstruct the same ordered context. The question is a separate input. Example IDs, labels, original logical forms, proofs, intermediate conclusions, strategy and depth never enter translation or reasoning.
2. Construct `TranslateRequest` with an empty context, fixed namespace and query support disabled. Requiring structural reachability would exclude legitimate unsupported goals. The `signed-translation-v1` prompt uses the production `PeTTaTranslationSignature` with a signed draft field, DSPy's JSON formatting, no demos and explicit polarity instructions. DSPy formats the messages only. The M3 provider makes one local generation with thinking disabled via the tokenizer chat template. No DSPy LM invocation, service cache, repair, fallback, JSON extraction or retries. Disabling the template's thinking mode makes no claim about internal computation.
3. Accept only a complete EOS/stop JSON object with the single field `draft`. Reject duplicate keys, truncation, prose and invalid schemas. Validate with `SignedTranslationDraft`, the service's mapping validator and benchmark checks. Require one statement per source index, one conclusion per rule, consistent unary or binary predicates, symbol or variable terms, and one ground query. Preserve model warnings for inspection. Syntactic validity does not guarantee a faithful translation.
4. The opt-in signed extension preserves the positive HTTP schema. An atom such as `{"predicate":"Blue","arguments":[{"kind":"symbol","value":"Ada"}],"negated":true}` compiles to `(Not (Blue Ada))`. Omitted polarity means positive. Only a single atomic Not wrapper is allowed. The production compiler still enforces ground facts, range-restricted conclusions, blocked heads, deterministic proof IDs and STVs. A rule can compile to `(Implication (And (Not (Blue $x)) (Sees $x Bob)) (Not (Tall $x)))`. The compiler toggles the question's polarity for the complementary query. Missing evidence never generates a negative fact.
5. A fresh Python subprocess receives only compiled statements, the two compiled queries and search settings. It requires an actual PeTTa handler and active PLN logic, inserts each statement with add_atom and runs query sequentially in the same KB. The worker uses timeout_sec=0 internally. One parent deadline bounds worker startup, insertion and all queries. Completed stage events survive a timeout. No engine state is shared across examples. Process startup costs time and concurrency is untested.

## Operational open-world policy

[policy.py](../src/nl2pettachainer/benchmarks/augmented/policy.py) implements **bounded-owa-v1**. Native inference rules including Bayesian inversion remain active. The policy inspects returned provenance without performing a second proof search. Its labels are relative to the supplied proposition, including when it is negative.

- Query both polarities at the first step budget. Only when both are empty, query both again at a strictly larger budget. Four completed empty responses yield `bounded_unknown` and Unknown. The alternative `abstain-v1` returns `no_evidence` and null instead. PeTTaChainer exposes neither remaining steps nor agenda size. A bounded Unknown can mask exhaustion. One empty pass, an incomplete pair, a timeout and a proven absence are distinct cases. The implementation never claims proven absence.
- Recognize only unit-strength, unit-confidence source IDs. Native storage normalizes explicit negative facts to zero-strength positive atoms. Recover that sign from the compiled source. Each `negated` wrapper flips the sign. For `by`, require a known unit implication and affirmative support for its antecedent or **every** member of its returned conjunction. A supported rule proves its signed head. Native wrappers account for negative conclusions. Negating an unsupported antecedent cannot justify denying a rule's conclusion.
- Combine recognized `merge/revision` children and align the complementary result to the original question by reversing its sign. Mirrored evidence is one direction of support. Opposing recognized signs, including a conflict in a revision, produce `conflict` and null. Never break ties by confidence.
- Every admitted answer must have positive confidence and strength matching its proof sign (0 or 1 within absolute tolerance 1e-9). Ordinary deduction can reduce confidence. Strength one alone is insufficient. Inversion, uncertain sources, unrecognized provenance, unsupported premises or inconsistent TVs cause `non_deductive` and null even alongside usable evidence, unless a recognized conflict already applies. With consistent support and no such issues, `deductive` yields True for the question or False for its opposite.
- Trust the native engine for grounding and proof construction. This conservative mapping covers observed proof forms. It cannot guarantee completeness, detect all hidden conflicts or make PLN equivalent to a classical reasoner. Preserve null outcomes in downstream accounting and report coverage. Freeze any alternative before evaluation.

## Records and recovery

- `run.json` holds the source manifest digest, code digest, Git revision, model revision, backend, thinking setting, generation configuration, prompt version and hash over a fixed neutral request, compiler contract, native versions/revisions, policy and search settings. Sessions include backend initialization times and runtime/device metadata where available.
- `predictions.jsonl` extends the baseline envelope with the rendered prompt digest, output cap, one model call, zero retries/repairs, options, translation, native trace, rationale, restored-call flag and elapsed seconds. `inference` retains raw completion, finish reason, input and generated token counts including EOS when available, duration or error. Missing counts are null or unavailable. `translation` holds the validated draft, compiled program, compilation time or error. `native.queries` stores side, steps, time, raw strings and parsed conclusions, proof trees, strength and confidence. Exhaustion is always null.
- Formalization includes message preparation, call and validation, excluding compilation. The call time includes tokenization and decoding. Native wall time includes process overhead. Initialization, insertion and summed completed query durations are separate. Total covers processing through classification, excluding row persistence. A restored call includes its original inference time once. Interrupted work outside completed stages and downtime are excluded.
- Backend and native errors are saved with null labels and stop the run. Formalization and compilation errors, incomplete search, timeout and policy abstentions persist with null labels. The runner continues past these. Setup errors such as missing packages or an invalid source fail before inference.
- Use a fresh output directory or repeat the same command with `--resume`. Limit is the total prefix length and can increase. Keep the **entire** output including `calls/` private. A Linux advisory lock protects a single writer. Recovery checks run identity, ordered unique IDs, seeds, prompts, validation, compilation and decisions. A torn final line is archived. Each model call has a durable intent and outcome keyed by position seed. An interruption during native search reuses the completed generation and restarts native execution. An interrupted generation caught by Python is recorded as a failure on resume. An intent without a durable outcome blocks resampling and needs review. Persisted failures are never retried. Use a fresh directory after code or configuration changes.

## Testing and interpretation

```sh
python -m pytest -q -rs tests/test_signed_compiler.py tests/test_augmented*.py
python -m pytest -q -rs
```

Use the NL2PLN pytest version and the [native setup](native-pln.md). Native tests skip explicitly when imports are unavailable. Require actual native passes before relying on these results. The deterministic fixture tests use no model weights. The augmented prompt and structured generation need substantially more tokens than the bare label prompt. Equal checkpoints, seeds and sampling settings do not equalize cost. Record truncations, failures, token counts, initializations, search and end-to-end timings separately. Do not upload ProofWriter or derived outputs without authorization.
