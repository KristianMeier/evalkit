"""Percentile bootstrap confidence intervals for means."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def bootstrap_means(values: Sequence[float], n_resamples: int = 10_000, seed: int | None = 0, chunk: int = 1000) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    out = np.empty(n_resamples)
    for start in range(0, n_resamples, chunk):
        k = min(chunk, n_resamples - start)
        idx = rng.integers(0, len(x), size=(k, len(x)))
        out[start:start + k] = x[idx].mean(axis=1)
    return out


def bootstrap_ci(values: Sequence[float], confidence: float = 0.95, n_resamples: int = 10_000, seed: int | None = 0) -> dict:
    """Mean with a percentile bootstrap CI. Returns {'mean', 'low', 'high', 'n'}.

    With n < 2 there is no spread to resample; the CI collapses to the mean (and is flagged).
    """
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n == 0:
        return {"mean": float("nan"), "low": float("nan"), "high": float("nan"), "n": 0}
    mean = float(x.mean())
    if n == 1 or np.all(x == x[0]):
        return {"mean": mean, "low": mean, "high": mean, "n": n, "degenerate": True}
    means = bootstrap_means(x, n_resamples, seed)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    return {"mean": mean, "low": float(low), "high": float(high), "n": n}
