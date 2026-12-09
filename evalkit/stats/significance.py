"""Paired comparison of two runs on the same examples."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from evalkit.stats.bootstrap import bootstrap_ci

EXACT_MAX_NONZERO = 16  # enumerate all 2^k sign flips up to this many non-zero differences


def sign_flip_p_value(diffs: np.ndarray, n_resamples: int = 20_000, seed: int | None = 0) -> float:
    """Two-sided paired permutation (sign-flip) test of mean difference == 0.

    Exact when there are few non-zero differences, Monte Carlo otherwise. Works for binary
    and continuous scores and makes no normality assumption.
    """
    d = diffs[diffs != 0]
    if len(d) == 0:
        return 1.0
    n_total = len(diffs)
    observed = abs(d.sum()) / n_total
    if len(d) <= EXACT_MAX_NONZERO:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=len(d))))
        null = np.abs(signs @ d) / n_total
        return float(np.mean(null >= observed - 1e-12))
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_resamples, len(d)))
    null = np.abs(signs @ d) / n_total
    return float((1 + np.sum(null >= observed - 1e-12)) / (n_resamples + 1))


@dataclass
class PairedResult:
    n: int
    mean_a: float
    mean_b: float
    diff: float          # mean(b - a)
    low: float           # CI of diff
    high: float
    p_value: float
    ci_a: tuple[float, float]
    ci_b: tuple[float, float]


def paired_comparison(a: Mapping[str, float], b: Mapping[str, float], confidence: float = 0.95, seed: int | None = 0) -> PairedResult:
    """Compare per-example scores of two runs on the examples both have a score for."""
    ids = sorted(set(a) & set(b))
    xa = np.array([a[i] for i in ids], dtype=float)
    xb = np.array([b[i] for i in ids], dtype=float)
    if len(ids) == 0:
        nan = float("nan")
        return PairedResult(0, nan, nan, nan, nan, nan, 1.0, (nan, nan), (nan, nan))
    d = xb - xa
    ci_d = bootstrap_ci(d, confidence=confidence, seed=seed)
    ci_a = bootstrap_ci(xa, confidence=confidence, seed=seed)
    ci_b = bootstrap_ci(xb, confidence=confidence, seed=seed)
    return PairedResult(
        n=len(ids), mean_a=float(xa.mean()), mean_b=float(xb.mean()), diff=float(d.mean()),
        low=ci_d["low"], high=ci_d["high"], p_value=sign_flip_p_value(d, seed=seed),
        ci_a=(ci_a["low"], ci_a["high"]), ci_b=(ci_b["low"], ci_b["high"]),
    )
