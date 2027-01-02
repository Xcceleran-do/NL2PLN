# Independent ProofWriter evaluation · M7

Aggregate research report · 29 December 2026

## Qwen3 with native PLN gained 20 points

On 1,000 held-out ProofWriter questions, the augmented system answered 768 correctly, compared with 568 for bare Qwen3-8B. Both arms used the same model checkpoint with thinking disabled. Augmentation reduced the error count from 432 to 232, a 46.30% relative reduction.

### Paired results

| Metric | Bare Qwen3 | NL2PLN + native PLN |
| --- | --- | --- |
| Correct / total | 568 / 1,000 | 768 / 1,000 |
| Incorrect, including nulls | 432 | 232 |
| Null predictions | 0 | 44 |
| Answer coverage | 100.00% | 95.60% |
| Accuracy among answers | 56.80% | 80.33% |
| Macro F1 | 52.96% | 78.45% |

Both systems were correct on 490 questions and both missed 154. The augmented system alone answered 278 correctly. Bare Qwen3 alone answered 78 correctly. The most common class was Unknown at 43.2%.

### Statistical evidence

The paired theory-cluster bootstrap gave a 95% interval of +16.39 to +23.56 percentage points. The two-sided clustered sign-flip test gave p ≈ 0.00010, the minimum reportable value with the plus-one correction and 10,000 draws.

Both analyses used seed 42. Each bootstrap draw resampled 614 theories with replacement and retained their questions. Accuracy weights individual questions. The sign-flip test swapped conditions for whole theories. Inference assumes independent theory clusters and, for the test, within-theory exchangeability under the null. The interval does not measure variability across model seeds or benchmarks.

### Comparison with the development pilot

On 100 development questions the baseline scored 62% and augmentation scored 74%, a 12-point gain. On the independent sample, baseline accuracy fell by 5.2 points and augmented accuracy rose by 2.8 points. The samples differ, so the larger gain cannot be assigned to a system change.

This experiment estimates the performance of the complete augmented pipeline. The prompt, output budget, translation step and classification policy also differ between arms. A separate ablation would be needed to isolate the contribution of native PLN alone.


## Largest gains on False and negative questions

### Per-class metrics

Each pair of columns presents bare Qwen3 first and the augmented system second. P is precision and R is recall. Null predictions count against recall. Macro F1 gives the three labels equal weight.

| Gold | n | P bare | P aug | R bare | R aug | F1 bare | F1 aug |
| --- | --- | --- | --- | --- | --- | --- | --- |
| True | 286 | 50.37% | 99.43% | 47.90% | 60.49% | 49.10% | 75.22% |
| False | 282 | 89.36% | 100.00% | 29.79% | 68.79% | 44.68% | 81.51% |
| Unknown | 432 | 54.73% | 68.20% | 80.32% | 92.82% | 65.10% | 78.63% |

The gain came from 110 additional correct False answers, 36 additional True answers and 54 additional Unknown answers. False recall improved by 39.0 points. The augmented system issued 194 False answers, all correct.

### Question polarity

| Polarity | n | Bare correct | Augmented correct | Δ pp |
| --- | --- | --- | --- | --- |
| Negative | 522 | 265 / 522 · 50.8% | 416 / 522 · 79.7% | +28.9 |
| Positive | 478 | 303 / 478 · 63.4% | 352 / 478 · 73.6% | +10.3 |

Negative questions contributed 151 of the 200 net gains. Positive questions contributed 49. Unlike the pilot, both groups improved. Polarity describes the question wording and is distinct from the gold label.

### Successful proof depth

| Depth | n | Bare correct | Augmented correct | Δ pp |
| --- | --- | --- | --- | --- |
| 0 | 95 | 91 / 95 · 95.8% | 94 / 95 · 98.9% | +3.2 |
| 1 | 94 | 31 / 94 · 33.0% | 93 / 94 · 98.9% | +66.0 |
| 2 | 95 | 28 / 95 · 29.5% | 74 / 95 · 77.9% | +48.4 |
| 3 | 94 | 33 / 94 · 35.1% | 55 / 94 · 58.5% | +23.4 |
| 4 | 95 | 17 / 95 · 17.9% | 33 / 95 · 34.7% | +16.8 |
| 5 | 95 | 21 / 95 · 22.1% | 18 / 95 · 18.9% | -3.2 |
| Unknown | 432 | 347 / 432 · 80.3% | 401 / 432 · 92.8% | +12.5 |

The largest gain was at depth one. The augmented system trailed by three questions at depth five. Unknown questions have no successful reference proof and form their own group.

All 1,000 items remain in the primary denominator. The same manifest order and per-position seeds were used in both arms. Subgroup comparisons are descriptive and have no separate multiplicity-adjusted significance claims.


## Reusing the same fact predicted failure

The pilot suggested that the native engine struggles when two rule conditions depend on the same underlying fact. We recorded this hypothesis before seeing final predictions. We checked for repeated fact IDs inside each supplied proof separately, using both reference proof formats. We excluded the 432 Unknown questions from this analysis.

| Reference proofs | n | Bare correct | Augmented correct |
| --- | --- | --- | --- |
| No proof reuses a fact | 355 | 158 (44.5%) | 333 (93.8%) |
| Some proofs reuse a fact | 42 | 18 (42.9%) | 33 (78.6%) |
| Every proof reuses a fact | 171 | 45 (26.3%) | 1 (0.6%) |

With at least one proof free of repeated facts, augmentation scored 366/397 (92.2%) versus 176/397 (44.3%) for bare Qwen3. Where every proof reused a fact, the pilot had 0/21 correct and the final sample had 1/171. Restricting this diagnostic to drafts with no detected mismatch gave 326/336 versus 0/155 for the augmented system.

### Augmented answers by proof depth and structure

| Depth | At least one reuse-free proof | Every proof reuses a fact |
| --- | --- | --- |
| 2 | 74 / 79 | 0 / 16 |
| 3 | 54 / 62 | 1 / 32 |
| 4 | 33 / 42 | 0 / 53 |
| 5 | 18 / 25 | 0 / 70 |

At depth five, 70/95 questions belonged to the all-reuse group. Augmentation answered 18/25 of the other questions correctly and 0/70 in the all-reuse group. The gap persists within each depth shown, although the groups can differ in other ways.

### What the native records establish

Of the 171 all-reuse questions, 166 received bounded Unknown, three failed translation validation, one led to abstention and one was correct. On that sole success, a rule mistranslated a fixed entity as a variable and changed the conclusion’s object. The recorded proof used two distinct source facts. This correct label does not demonstrate support for the reference derivation.

The pattern supports the M6.3 hypothesis. PeTTaChainer checks for common fact evidence when combining premises. The annotations may omit alternative proofs, and an empty search result does not establish why a particular branch failed. No gold proof entered either pipeline.


## High structural validity, with semantic errors

### Recorded outcomes

| Augmented outcome | Rows | Correct | Interpretation |
| --- | --- | --- | --- |
| Deductive | 368 | 367 | 282 rule applications, 86 retrievals |
| Bounded Unknown | 588 | 401 | No result on either side at both budgets |
| Non-deductive | 18 | 0 | Abstained |
| Formalization failure | 26 | 0 | No program to execute |

All 1,000 outputs parsed as JSON. Seventeen used invalid atom syntax and nine failed the input-slot contract. All 974 valid drafts compiled and ran natively. No native error, timeout, incomplete search or conflict was recorded. The 18 abstentions comprised 15 unsupported antecedents, two inconsistent truth values and one Bayesian inversion.

Of 278 augmented-only wins, 198 used rule applications, four used direct retrieval and 76 came from bounded Unknown. Among 187 incorrect bounded Unknowns, 166 had repeated facts in every annotated proof. The alternative abstain-v2 policy yielded 36.70% overall accuracy and 36.80% coverage. The decision to return bounded Unknown materially affects performance.

### Semantic audit

After scoring, the audit compared signed predicates, ordered arguments, variable bindings, rule conditions and questions against annotations. It allowed consistent predicate aliases, variable renaming, normalized entity spacing and reordered conjuncts. Among 974 drafts, 861 passed the screen and 113 were flagged. Of the flagged drafts, 85 nevertheless yielded the correct answer.

There were 102 rows with slot differences and 14 with inconsistent predicate naming, including three with both. Differences spanned 102 rule, 16 fact and one query slot. A difference can reflect an alternate representation. These counts measure structural disagreement, not an exact semantic error rate.

In the only incorrect deductive prediction, the formalizer changed the subject of the question. A fact supported that substituted query. Other observed errors included dropped conditions, reversed relations and substitution of variables for constants.

Abstention and validation failure produced 44 null predictions. All counted as incorrect. No answer was retried or removed. Correct classification cannot be taken as proof of faithful translation.


## The augmented command took 49.7× longer

| Recorded cost | Bare Qwen3 | Augmented |
| --- | --- | --- |
| Model calls / retries / repairs | 1,000 / 0 / 0 | 1,000 / 0 / 0 |
| Input tokens | 235,152 | 496,850 |
| Generated tokens | 2,000 | 235,919 |
| Maximum new tokens per call | 16 | 4,096 |
| Model initialization | 117.38 s | 22.49 s |
| Model inference sum | 363.89 s | 20,305.41 s |
| Command wall time | 8 min 09 s | 6 h 45 min 10 s |
| Sampled GPU peaks, MiB | 7,371 / 8,823 | 7,671 / 9,151 |

Formalization took 20,324.24 s including generation. Compilation took 1.09 s. Native workers used 3,949.05 s including 3,443.52 s initialization, 84.20 s insertion, 177.75 s reasoning and process overhead. Augmented median and p95 row times were 23.65 and 33.08 s. Average generation throughput was 11.62 output tokens/s.

The two commands and 12.30 s of evaluation totaled 6 h 53 min 32 s. Kaggle’s last log event was at 7 h 00 min 03 s including setup and export, excluding queue time. Both arms ran once on the same two 15 GiB Tesla T4s. Equal call counts did not equalize compute.

### Frozen protocol

AI2 ProofWriter V2020.12.3 OWA depth-5 test, ordered sample of 1,000 from 614 theories. No theory, complete premise set or premise–question pair overlapped the pilot or two additional development validation sets. Standalone question wording can repeat. This check cannot rule out pretraining exposure.

Qwen/Qwen3-8B, thinking disabled, balanced FP16, sampling at temperature 0.7, top-p 0.8, top-k 20, min-p 0 and seed 42 plus zero-based position. Prompts owa-v1 and compact-signed-v2. Native PeTTa PLN used isolated workers, 200 steps, 400 on empty evidence and a 60 s deadline. Primary policy bounded-owa-v2.

### Verification

The archive digest matched the final log. All 2,000 ordered predictions, 1,000 call journals and 974 compiled programs were verified. Both prediction streams reconstructed exactly from private logs. All 12 evaluation files matched local recomputation byte for byte.

The accompanying reproducibility guide lists the source revisions, dataset checksums and scoring procedure. The public release excludes per-question data, model outputs and private execution logs.
