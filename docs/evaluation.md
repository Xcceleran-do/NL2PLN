# Paired benchmark workflow

The [evaluator](../src/nl2pettachainer/benchmarks/evaluation/) scores saved bare and augmented predictions in manifest order. It needs the original local data and the same production schema and DSPy formatter used at generation time. It never starts a model, imports the PeTTa runtime for execution, calls a provider, repairs records or runs a native query. Keep evaluation outputs private and outside the checkout. They contain labels and identifiers.

## From source to report

1. Follow [ProofWriter preparation](proofwriter.md) for authorized acquisition, source checksums, OWA selection, sampling and manifest verification. Use a development split for design work. Freeze a separate test manifest.
2. Prepare the [native runtime](native-pln.md) and a compatible [GPU environment](baseline.md). Run both pipelines from the same clean checkout with the same model, full checkpoint revision, tokenizer, hardware, precision, sampling parameters and position-based seeds. Confirm authorization before third-party processing.
3. Run the [bare baseline](baseline.md) and [augmented pipeline](augmented.md) against the **same** manifest. Both use ModelInput. Only the evaluator joins predictions to gold labels and evaluation annotations for scoring. Keep the entire output of each run including run.json, predictions.jsonl and the augmented calls directory.
4. Evaluate finished, inactive run directories. Inspect the coverage, failure table, subgroup counts and paired uncertainty alongside accuracy. Use a new directory for every analysis. Preserve the evaluator revision, input checksums and output files.

Example commands below assume an activated environment, a working directory of NL2PLN and an authorized GPU run. Set MODEL, REVISION, DEVICE and PRECISION to the frozen configuration. The commands intentionally use different token limits. Substitute the appropriate split and output directories for each run.

```bash
set -e
data=../data/proofwriter
root="$data/raw/proofwriter-dataset-V2020.12.3"
manifest="$data/prepared/dev-100/manifest.json"
python -m nl2pettachainer.benchmarks --root "$root" verify "$manifest"
common=(--root "$root" --manifest "$manifest" --backend transformers
  --model "$MODEL" --revision "$REVISION" --device "$DEVICE" --precision "$PRECISION"
  --seed 42 --temperature 0.7 --top-p 0.8 --top-k 20 --min-p 0)
python -m nl2pettachainer.benchmarks.baseline "${common[@]}" \
  --max-new-tokens 16 --out ../bare-run
python -m nl2pettachainer.benchmarks.augmented "${common[@]}" \
  --max-new-tokens 4096 --steps 200 --confirm-steps 400 --timeout-seconds 60 \
  --policy bounded-owa-v1 --out ../augmented-run
```

For offline scoring, set root and manifest as above. This command can run separately without GPU dependencies.

```bash
python -m nl2pettachainer.benchmarks.evaluation \
  --root "$root" --manifest "$manifest" --baseline ../bare-run \
  --augmented ../augmented-run --out ../paired-report \
  --seed 42 --repetitions 10000
```

The evaluation seed controls resampling only. Add `--partial` for matching nonempty, incomplete dev prefixes. Both runs must contain exactly that prefix. Add `--synthetic` for a fake baseline and fixture-based augmented run. These switches are independent. Without them, incomplete or synthetic runs fail. Each file carries the evaluation mode. A complete run can contain recorded failures. A missing row is an alignment error.

## Validation and boundaries

- Verify the manifest digest, release, split, source and inputs checksums, deterministic sample selection and ordered IDs through the M2 loader. Reject duplicates, gaps, extra IDs, reordered rows, malformed JSON, torn writes and mismatched run types. Never silently take an intersection.
- Require schema version 1 and matching source, repository and benchmark code digests across conditions. Check the Python and Pydantic versions, platform, configuration fingerprints, per-position seed, prompt identity, initialization session ranges, output cap, thinking flag and synthetic tags. Real runs require the Transformers provider, identical model settings and runtime metadata including the resolved revision, GPU details, template digest and device map. Only the output cap can differ among generation settings. Explicit synthetic mode permits the specific fake and fixture providers with distinct identities.
- Reuse read-only runner validation. Reparse the baseline completion. For augmented rows re-render the DSPy messages from ModelInput, check prompt hashes, revalidate the saved response, recompile deterministically, verify the call journal, check parsed answers against raw native results for successful traces and rerun the recorded decision rule. Only compiled expressions and stored proof traces enter policy replay. No original logical forms or supplied proof annotations enter either condition.
- Missing evidence in a valid recorded failure differs from a corrupt artifact. Inconsistent records fail validation. Restore incomplete writes through the original runner before scoring. The evaluator never calls writer recovery. Digests detect inconsistency and do not authenticate a producer. Archive trusted, immutable input copies and use the matching code and formatter versions.

## Question-level measures

Let N count every aligned question, C correct labels, A non-null answers and U = N − A. Unknown is an ordinary label. Null includes execution errors, malformed answers and abstentions.

| Measure | Definition |
|---|---|
| Primary accuracy | C / N |
| Incorrect and wrong-label counts | N − C and A − C respectively |
| Coverage | A / N |
| Conditional accuracy | C / A |
| Precision of class k | TP / number predicted k |
| Recall of class k | TP / number with gold k, including null predictions |
| F1 of class k | 2 TP / (gold count + predicted count) |
| Macro F1 | Equal mean over True, False and Unknown with undefined class F1 contributing zero |
| Majority reference | Largest gold count / N, with all tied labels reported |
| Improvement in points | 100 × (augmented accuracy − baseline accuracy) |
| Relative error reduction | (baseline errors − augmented errors) / baseline errors |

Undefined ratios are JSON null or blank CSV cells. Empty groups have zero counts and undefined rates. The overall macro F1 is null for N = 0. The majority reference describes the evaluated distribution and is never an input to generation. The confusion matrix uses gold rows and prediction columns with a fourth null column. Negative improvements and negative error reductions are retained.

Group by label, proof depth, theory maximum depth, question polarity, strategy, theory ID, proof length, fact count and rule count. Unknown has its own depth and length group. Its failed-search QDep never becomes a successful proof depth. A terminal quoted plus or minus in the question representation identifies polarity. Unrecognized or missing annotations are unavailable. Emit zero-count rows for expected labels, polarities and depth levels through the selected subset maximum. Other dimensions enumerate observed values. Subgroups are descriptive.

## Paired uncertainty

For question i, set dᵢ to the augmented correctness indicator minus baseline correctness. The point estimate is the mean of dᵢ, also (augmented-only correct − baseline-only correct) / N. Report both correct and both incorrect as well. Assume distinct theory IDs define independent clusters. Questions within one theory can be dependent.

- For G theories, sort by ID, draw G theories uniformly with replacement and retain every question of each selected theory including multiplicity. Divide the sum of selected differences by the sum of selected cluster sizes. This retains question weighting for unequal sizes. Use a local seeded generator. Report the linearly interpolated 2.5th and 97.5th percentiles in points. See [cluster resampling guidance](https://www.sciencedirect.com/science/article/pii/S0304407622000781).
- Test a stronger null of exchangeability of the two conditions within each whole theory. Flip the sign of each theory's summed difference independently. Compare absolute totals, counting ties as extreme. Enumerate all signs through 16 nonzero clusters. Beyond that, use a separate seeded stream, the requested number of repetitions B and (extreme draws + 1) / (B + 1). Zero-sum clusters do not affect this test. See [Winkler et al. on block exchangeability](https://orbi.uliege.be/bitstream/2268/210172/1/Winkler%20et%20al.%20-%202014%20-%20Permutation%20inference%20for%20the%20general%20linear%20model.pdf#page=7).
- With fewer than two clusters both interval and test are unavailable. Small or unrepresentative samples, shared templates across theories and stratified selection limit interpretation. The bootstrap describes uncertainty under the cluster model, without survey-design weights or repeated generation seeds. A degenerate interval is possible. An observed difference alone cannot establish significance. No independent-question McNemar claim is made.

## Failures and policy replay

The baseline distinguishes ok, invalid, empty, thinking, truncated, unfinished and backend_error. Augmented failures include backend_error, formalization_error, compilation_error, native_error, timeout and incomplete_search. The [native policy](augmented.md) distinguishes deductive, non_deductive (including inversion or unsupported evidence), conflict, bounded_unknown and no_evidence. A bounded Unknown can be correct or incorrect. These are execution outcomes. Valid syntax cannot establish semantic translation quality. Use the blank manual fields for separately reviewed causes and join by ID to the private source and prediction records.

The sensitivity export applies the other of bounded-owa-v1 and abstain-v1 to the same stored evidence. Four complete empty results across the two budgets give an operational Unknown or a null abstention respectively. Neither proves exhaustive search. Failed or incomplete traces have no valid replay, retain null outcomes in the denominator and carry an explicit reason. Never overwrite the recorded decision or choose a policy using test accuracy.

## Time, cost and artifacts

Every available measurement has an observed count, missing count, observed sum, arithmetic mean, median, p90, p95 and p99. Percentiles use linear interpolation at (count − 1) × p. Empty measurements are unavailable, while a measured zero is retained. Token sums with omissions are partial totals. Output counts include generated EOS when recorded. The baseline makes one call per row with no repairs. The augmented runner journals individual calls and records retries and repairs.

Report summed initialization across sessions, including failed attempts, plus either recorded baseline model time or augmented total row time. Baseline end-to-end time is unavailable. Do not add nested model time, formalization, compilation, native worker, initialization, insertion and completed queries again. A timeout may preserve only completed stages. These totals omit unrecorded interrupted work and downtime. Actual experiment wall time requires an external clock. Equal seeds and one call per condition do not equalize token limits, native overhead or executed work.

| Output | Contents |
|---|---|
| report.md | Human-readable summary and caveats |
| metrics.json, confusion.csv | Pipeline and class measures, gold-by-prediction counts |
| comparison.json | Paired counts, differences, seed, repetitions, cluster interval and test |
| subgroups.csv | Long-format group counts, accuracy and coverage for both pipelines |
| failures.json | Per-status totals, correct, incorrect and null counts |
| costs.json | Observed stage times, token and call distributions, timer scope |
| provenance.json | Source run metadata, prediction digests, model, hardware, search and generation settings |
| per-example-results.jsonl | Aligned ID, evaluation annotations, statuses, correctness and measurements |
| sensitivity.json, alternative-policy.jsonl | Separate policy summary, paired comparison, decisions and replay availability |
| manual-review.csv | ID-linked review queue with empty category, reviewer and notes |

Run `python -m pytest -q -rs tests/evaluation` for offline unit and integration tests with synthetic inputs. Run `python -m pytest -q -rs` in the native test environment for the complete suite. No plotting, model download or new statistical dependency is required.
