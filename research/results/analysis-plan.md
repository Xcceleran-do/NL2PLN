# M7 evaluation plan

Frozen before examining any predictions. The existing M5 evaluator is primary. Score all 1,000 ordered questions. Null counts as incorrect. Use the recorded baseline and bounded-owa-v2. Use 10,000 theory-cluster bootstrap and sign-flip draws with seed 42. Report abstain-v2 as sensitivity only.

Test the M6.3 observation on annotated successful proofs. Count repeated triple identifiers separately within each alternative proof. Group by whether all supplied proofs share evidence, some do, or none do. Main descriptive comparison pairs all-reuse against at least one reuse-free proof. Report both arms' accuracy, valid formalizations and native outcomes, stratify by successful proof depth. Unknown has no successful proof and is separate. No claim of exhaustiveness or causal identification.

Audit the stored typed translation against source annotations after scoring. Check signed predicates, ordered arguments, constants vs variables, rule conditions and query. Consistent predicate renaming, variable renaming within a rule, safe entity spacing and conjunction order are permitted. Count malformed outputs separately. Preserve flagged slots for review. No rescoring, regeneration, evidence injection or post-selection.
