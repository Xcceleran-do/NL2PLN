"""Paired question accuracy with whole-theory resampling."""

from collections import defaultdict
from itertools import product
from random import Random

from .metrics import ratio


def percentile(ordered: list[float], p: float) -> float:
    index = (len(ordered) - 1) * p
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def _sign_test(totals: list[int], seed: int, repetitions: int) -> dict:
    """Swap conditions for whole clusters under joint exchangeability within each theory."""
    values = [v for v in totals if v]
    observed = abs(sum(values))
    if len(values) <= 16:
        flips = product((-1, 1), repeat=len(values))
        hits = sum(abs(sum(s * x for s, x in zip(signs, values))) >= observed for signs in flips)
        draws = 2 ** len(values)
        return {"method": "exact_cluster_sign_flip", "draws": draws, "p_two_sided": hits / draws}
    rng = Random(f"sign:{seed}")
    hits = 0
    for _ in range(repetitions):
        value = sum(x if rng.getrandbits(1) else -x for x in values)
        hits += abs(value) >= observed
    return {
        "method": "monte_carlo_cluster_sign_flip", "draws": repetitions,
        "p_two_sided": (hits + 1) / (repetitions + 1),
    }


def compare(
    theories: list[str], baseline: list[bool], augmented: list[bool],
    *, seed: int = 42, repetitions: int = 10_000,
) -> dict:
    if repetitions < 2 or not theories:
        raise ValueError("require paired observations and at least two bootstrap repetitions")
    counts = {"both_correct": 0, "both_incorrect": 0, "baseline_only": 0, "augmented_only": 0}
    grouped = defaultdict(list)
    for theory, a, b in zip(theories, baseline, augmented, strict=True):
        if a == b:
            counts["both_correct" if a else "both_incorrect"] += 1
        else:
            counts["baseline_only" if a else "augmented_only"] += 1
        grouped[theory].append(int(b) - int(a))

    clusters = [(sum(values), len(values)) for _, values in sorted(grouped.items())]
    delta = counts["augmented_only"] - counts["baseline_only"]
    n = len(theories)
    result = {
        "n": n, **counts, "theory_clusters": len(clusters),
        "accuracy_difference": delta / n, "improvement_pp": 100 * delta / n,
        "relative_error_reduction": ratio(delta, n - sum(baseline)),
        "seed": seed, "bootstrap_repetitions": repetitions, "ci95_pp": None,
        "test": None, "method": "paired_theory_percentile_bootstrap",
    }
    if len(clusters) < 2:
        result["limitation"] = "Fewer than two theories. Cluster inference unavailable."
        return result

    rng = Random(seed)
    samples = []
    for _ in range(repetitions):
        change = size = 0
        for total, length in rng.choices(clusters, k=len(clusters)):
            change += total
            size += length
        samples.append(100 * change / size)
    samples.sort()
    result["ci95_pp"] = [percentile(samples, p) for p in (0.025, 0.975)]
    result["test"] = _sign_test([total for total, _ in clusters], seed, repetitions)
    return result
