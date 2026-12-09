"""Checks that evalkit's statistics do what they claim, by simulation.

    uv run python examples/stats_check.py

1. Coverage: how often the 95% bootstrap CI contains the true accuracy.
2. False positives: how often `compare` flags a regression when nothing changed.
3. Power: how often it catches a real 10-point drop.
"""

import numpy as np

from evalkit.stats.bootstrap import bootstrap_ci
from evalkit.stats.significance import paired_comparison

SIMS = 1000


def coverage(n: int, p: float = 0.7) -> float:
    rng = np.random.default_rng(n)
    hits = 0
    for i in range(SIMS):
        ci = bootstrap_ci(rng.binomial(1, p, n), n_resamples=2000, seed=i)
        hits += ci["low"] <= p <= ci["high"]
    return hits / SIMS


def flag_rate(n: int, p_a: float, p_b: float, threshold: float = 0.02, alpha: float = 0.05) -> float:
    """Share of simulated comparisons flagged as regression. Examples have their own difficulty,
    so the two runs are correlated per example, as in real evals."""
    rng = np.random.default_rng(1000 + n)
    flagged = 0
    for i in range(SIMS):
        difficulty = rng.uniform(0, 1, n)
        a = (difficulty + rng.normal(0, 0.15, n) < p_a).astype(float)
        b = (difficulty + rng.normal(0, 0.15, n) < p_b).astype(float)
        r = paired_comparison({str(k): v for k, v in enumerate(a)}, {str(k): v for k, v in enumerate(b)}, seed=i)
        flagged += r.p_value < alpha and r.diff < 0 and -r.diff > threshold
    return flagged / SIMS


if __name__ == "__main__":
    print(f"{SIMS} simulations each")
    for n in (20, 50, 200):
        print(f"n={n:<4} CI coverage {coverage(n):.3f}   false regressions {flag_rate(n, 0.7, 0.7):.3f}   "
              f"caught 10-pt drop {flag_rate(n, 0.7, 0.6):.3f}")
