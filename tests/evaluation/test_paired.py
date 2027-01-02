import pytest

from nl2pettachainer.benchmarks.evaluation.groups import annotations, breakdowns
from nl2pettachainer.benchmarks.evaluation.paired import compare, percentile


def test_counts_sign_and_relative_reduction():
    result = compare(
        ["A", "B", "C", "D", "D"], [True, False, True, False, False],
        [True, False, False, True, True], repetitions=100,
    )
    assert result["both_correct"] == result["both_incorrect"] == result["baseline_only"] == 1
    assert result["augmented_only"] == 2 and result["improvement_pp"] == 20
    assert result["accuracy_difference"] == 0.2 and result["theory_clusters"] == 4
    assert result["relative_error_reduction"] == pytest.approx(1/3)
    # Only totals -1 and +2 contribute. Every flip has absolute sum at least one.
    assert result["test"]["draws"] == 4 and result["test"]["p_two_sided"] == 1


def test_resampling_retains_whole_theories_and_question_weights():
    # Cluster A always cancels. Cluster B contributes one. Possible draws give 0, 1/3 or 1.
    args = (["A", "A", "B"], [True, False, False], [False, True, True])
    result = compare(*args, seed=123, repetitions=200)
    assert result == compare(*args, seed=123, repetitions=200)
    assert result["improvement_pp"] == pytest.approx(100/3)
    assert result["ci95_pp"] == [0, 100]
    assert result["test"]["draws"] == 2
    assert percentile([1, 2, 3, 4], 0.25) == 1.75


def test_unequal_clusters_identical_effect_per_question():
    result = compare(["A", "A", "B"], [False]*3, [True]*3, repetitions=20)
    assert result["ci95_pp"] == [100, 100]
    assert result["test"]["p_two_sided"] == 0.5


def test_perfect_baseline_and_single_cluster():
    result = compare(["A", "A"], [True, True], [True, False])
    assert result["relative_error_reduction"] is None and result["improvement_pp"] == -50
    assert result["test"] is result["ci95_pp"] is None
    with pytest.raises(ValueError):
        compare(["A"], [], [True])
    with pytest.raises(ValueError):
        compare(["A"], [True], [True], repetitions=1)


def test_monte_carlo_and_zero_discordance():
    args = ([str(i) for i in range(30)], [False]*30, [True]*30)
    result = compare(*args, seed=7, repetitions=50)
    assert result == compare(*args, seed=7, repetitions=50)
    assert result["test"]["method"] == "monte_carlo_cluster_sign_flip"
    assert result["test"]["p_two_sided"] >= 1/51
    no_change = compare(["A", "B"], [True, False], [True, False], repetitions=10)
    assert no_change["ci95_pp"] == [0, 0] and no_change["test"]["p_two_sided"] == 1


def test_subgroups_and_unknown_depth(runs):
    examples = runs.read().examples
    unknown = next(e for e in examples if e.label == "Unknown")
    assert unknown.question_annotations["QDep"] == 2
    assert annotations(unknown)["proof_depth"] is annotations(unknown)["proof_length"] is None
    results = breakdowns(examples, [None] * 3)
    rows = {(r["dimension"], r["group"]): r for r in results}
    assert rows["proof_depth", "2"]["n"] == 2
    assert rows["proof_depth", "Unknown"]["n"] == 1
    assert rows["proof_depth", "1"]["accuracy"] is None
    assert rows["theory_depth", "2"]["n"] == 3
    assert rows["polarity", "negative"]["n"] == 1
    assert rows["polarity", "positive"]["n"] == 2
    assert rows["strategy", "hidden-strategy"]["n"] == 3
    assert rows["theory_id", "hidden-theory"]["null"] == 3
