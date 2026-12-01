"""Small, dependency-free statistics used by the validation harness."""

from __future__ import annotations

import math
import random
from typing import Callable, Optional, Sequence

# Below this many scored cases, any accuracy percentage is too imprecise to
# support a claim; reports must say so next to the number.
SMALL_N_THRESHOLD = 20


def wilson_interval(successes: int, n: int, z: float = 1.96) -> Optional[tuple[float, float]]:
    """Wilson score interval for a binomial proportion. None when n == 0."""
    if n <= 0:
        return None
    if not (0 <= successes <= n):
        raise ValueError("successes must be between 0 and n")
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[Sequence[float]], float] = lambda v: sum(v) / len(v),
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Optional[tuple[float, float]]:
    """Percentile bootstrap CI. Seeded so a report is reproducible."""
    if not values:
        return None
    rng = random.Random(seed)
    n = len(values)
    stats = sorted(stat([values[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    lo = stats[int((alpha / 2) * n_boot)]
    hi = stats[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return lo, hi


def brier_score(probs: Sequence[float], outcomes: Sequence[int]) -> Optional[float]:
    """Mean squared error between a stated probability and a 0/1 outcome."""
    if len(probs) != len(outcomes):
        raise ValueError("probs and outcomes must be the same length")
    if not probs:
        return None
    return sum((p - o) ** 2 for p, o in zip(probs, outcomes)) / len(probs)


def reliability_by_group(
    groups: Sequence[str], correct: Sequence[bool], scores: Sequence[float]
) -> dict[str, dict]:
    """Per-group (e.g. confidence tier) n, accuracy with Wilson interval, and
    mean stated score. Answers: does a HIGH tier beat a LOW tier?"""
    out: dict[str, dict] = {}
    for g in sorted(set(groups)):
        idx = [i for i, x in enumerate(groups) if x == g]
        k = sum(1 for i in idx if correct[i])
        ci = wilson_interval(k, len(idx))
        out[g] = {
            "n": len(idx),
            "correct": k,
            "accuracy": k / len(idx),
            "wilson_95": list(ci) if ci else None,
            "mean_stated_score": sum(scores[i] for i in idx) / len(idx),
        }
    return out


def tier_ordering_holds(reliability: dict[str, dict]) -> Optional[bool]:
    """True iff accuracy is non-decreasing from low -> medium -> high across
    the tiers that have data. None when fewer than two tiers are populated
    (nothing to order)."""
    order = [t for t in ("low", "medium", "high") if t in reliability]
    if len(order) < 2:
        return None
    accs = [reliability[t]["accuracy"] for t in order]
    return all(a <= b for a, b in zip(accs, accs[1:]))


def cohens_kappa(a: Sequence[bool], b: Sequence[bool]) -> Optional[float]:
    """Cohen's kappa for two raters' binary labels. None if undefined
    (no items, or chance agreement is 1.0 so kappa is 0/0)."""
    if len(a) != len(b):
        raise ValueError("raters must label the same items")
    n = len(a)
    if n == 0:
        return None
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe >= 1.0:
        return None
    return (po - pe) / (1 - pe)


def precision_recall(true_pos: int, false_pos: int, false_neg: int) -> dict:
    p = true_pos / (true_pos + false_pos) if (true_pos + false_pos) else None
    r = true_pos / (true_pos + false_neg) if (true_pos + false_neg) else None
    return {"precision": p, "recall": r}
