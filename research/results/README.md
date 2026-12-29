# ProofWriter results · M7

[Read the report (PDF)](report.pdf) · [Read in GitHub](report.md) · [Reproduce the experiment](reproduction.md)

The paired evaluation used one held-out sample of 1,000 questions from 614 theories. Qwen3-8B with thinking disabled answered 568 correctly. Adding NL2PLN and native PeTTaChainer raised that count to 768. The estimated gain was **20.00 percentage points**, with a 95% theory-cluster bootstrap interval of +16.39 to +23.56 points.

## Evidence index

| File | What it contains |
|---|---|
| [Analysis plan](analysis-plan.md) | Primary endpoint and hypothesis recorded before reviewing predictions |
| [Metrics](metrics.json) and [confusion matrices](confusion.csv) | Accuracy, coverage, per-class scores and a separate null column |
| [Paired comparison](comparison.json) | Correctness pairs, relative error reduction, bootstrap and sign-flip statistics |
| [Subgroups](subgroups.csv) | Counts by gold label, successful proof depth and question polarity |
| [Proof structure](proof-structure.csv) | Fact reuse by depth and translation-screen results |
| [Failures](failures.json) and [sensitivity](sensitivity.json) | Execution categories and offline replay under `abstain-v2` |
| [Costs](costs.json) | Timing distributions, observed counts and tokens. Missing values indicate unmeasured quantities |
| [Checksums](SHA256SUMS) | Integrity of the published reports, results and final reproduction files |

## What failed

| Augmented outcome | Questions | Correct | Incorrect |
|---|---:|---:|---:|
| Deductive answer | 368 | 367 | 1 |
| Bounded Unknown | 588 | 401 | 187 |
| Abstained on non-deductive evidence | 18 | 0 | 18 |
| Formalization failed validation | 26 | 0 | 26 |
| Total | 1,000 | 768 | 232 |

All 974 valid drafts compiled and ran on the native engine. The 26 validation failures comprised 17 invalid atom expressions and nine slot-contract errors. Of 18 abstentions, 15 involved unsupported antecedents, two had inconsistent truth values and one involved Bayesian inversion. No native runtime failure or timeout was recorded.

A bounded Unknown means neither polarity returned evidence within the configured searches. It cannot establish that search was exhaustive. Replaying the cached evidence under `abstain-v2` yielded 36.70% accuracy at 36.80% coverage. Both policies count null outcomes as incorrect.

## Shared evidence

For each successful reference proof, the audit checks whether a fact identifier occurs more than once **within that proof**. The alternatives are checked separately. Reusing a rule alone does not qualify.

| Annotated proofs | Questions | Bare correct | Augmented correct |
|---|---:|---:|---:|
| No proof reuses a fact | 355 | 158 | 333 |
| Some proofs reuse a fact | 42 | 18 | 33 |
| Every proof reuses a fact | 171 | 45 | 1 |
| Unknown, no successful proof | 432 | 347 | 401 |

In the CSV, `any_disjoint` combines `none` and `some`. Do not add it again when counting questions. The `total` rows combine depths. Theory counts can overlap across groups. The `clean` columns count valid drafts without detected structural discrepancies and correct answers within that subset. The screen cannot certify semantic equivalence.

Of the 187 incorrect bounded Unknown answers, 166 fell in the all-reuse group. The one correct answer in that group came from an altered translation. This pattern supports the development hypothesis about dependent evidence. The annotations may omit alternative proofs, and the traces cannot establish the cause of every failed search.

## Release boundary

These are aggregate publication copies. They omit private notebook identifiers, row references and example details. The original private reports and model records remain separate. The JSON outputs are unchanged. CSV files use LF line endings and the subgroup table omits theory-level identifiers. The test data, prepared manifests, logs, journals and individual predictions are excluded.
