"""Agreement statistics between a judge and human raters, each with a bootstrap CI."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy import stats


def cohen_kappa(a: Sequence[float], b: Sequence[float], categories: Sequence[float], weights: str | None = None) -> float:
    """Cohen's kappa. `weights`: None (unweighted), "linear" or "quadratic" (for ordinal scales).

    Returns nan when chance agreement is total (e.g. both raters used one category only).
    """
    k = len(categories)
    cats = np.asarray(categories, dtype=float)
    ia = np.searchsorted(cats, np.asarray(a, dtype=float))
    ib = np.searchsorted(cats, np.asarray(b, dtype=float))
    if len(ia) == 0:
        return math.nan
    obs = np.bincount(ia * k + ib, minlength=k * k).reshape(k, k) / len(ia)
    exp = np.outer(obs.sum(axis=1), obs.sum(axis=0))
    i, j = np.indices((k, k))
    if weights is None:
        w = (i != j).astype(float)
    elif weights == "linear":
        w = np.abs(i - j) / (k - 1)
    elif weights == "quadratic":
        w = ((i - j) / (k - 1)) ** 2
    else:
        raise ValueError("weights must be None, 'linear' or 'quadratic'")
    denom = (w * exp).sum()
    if denom == 0:
        return math.nan
    return float(1 - (w * obs).sum() / denom)


def _boot(fn, n: int, n_resamples: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_resamples):
        v = fn(rng.integers(0, n, n))
        if not math.isnan(v):
            vals.append(v)
    if len(vals) < n_resamples * 0.5:
        return math.nan, math.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if np.all(x == x[0]) or np.all(y == y[0]):
        return math.nan
    return float(np.corrcoef(stats.rankdata(x), stats.rankdata(y))[0, 1])  # Spearman = Pearson on ranks


def agreement_report(human: Sequence[float], judge: Sequence[float], categories: Sequence[float],
                     n_resamples: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Everything the calibration page shows for one judge configuration.

    Ordinal scales use quadratic-weighted kappa as the headline (a 4-vs-5 disagreement costs
    less than 1-vs-5); binary rubrics use plain kappa.
    """
    h = np.asarray(human, dtype=float)
    j = np.asarray(judge, dtype=float)
    n = len(h)
    binary = len(categories) == 2
    weights = None if binary else "quadratic"
    out: dict[str, Any] = {"n": n, "weights": weights or "none"}
    if n == 0:
        return out
    kappa = cohen_kappa(h, j, categories, weights)
    out["kappa"] = {"value": kappa, **dict(zip(("low", "high"),
                    _boot(lambda ix: cohen_kappa(h[ix], j[ix], categories, weights), n, n_resamples, seed)))}
    if not binary:
        unw = cohen_kappa(h, j, categories, None)
        out["kappa_unweighted"] = {"value": unw, **dict(zip(("low", "high"),
                                   _boot(lambda ix: cohen_kappa(h[ix], j[ix], categories, None), n, n_resamples, seed)))}
        out["spearman"] = {"value": _spearman(h, j), **dict(zip(("low", "high"),
                           _boot(lambda ix: _spearman(h[ix], j[ix]), n, n_resamples, seed)))}
        out["within_one"] = float(np.mean(np.abs(h - j) <= 1))
    agree = (h == j).astype(float)
    out["exact"] = {"value": float(agree.mean()), **dict(zip(("low", "high"),
                    _boot(lambda ix: float(agree[ix].mean()), n, n_resamples, seed)))}
    diff = j - h
    out["bias"] = {"value": float(diff.mean()), **dict(zip(("low", "high"),
                   _boot(lambda ix: float(diff[ix].mean()), n, n_resamples, seed)))}
    idx = {c: i for i, c in enumerate(categories)}
    cm = [[0] * len(categories) for _ in categories]
    for x, y in zip(h, j):
        cm[idx[x]][idx[y]] += 1
    out["confusion"] = cm  # rows: human, columns: judge
    return out


def kappa_difference(h: Sequence[float], j_old: Sequence[float], j_new: Sequence[float], categories: Sequence[float],
                     n_resamples: int = 2000, seed: int = 0) -> dict[str, float]:
    """Paired bootstrap of kappa(new) - kappa(old) on the same items: did the rubric change help?"""
    h, a, b = (np.asarray(x, dtype=float) for x in (h, j_old, j_new))
    weights = None if len(categories) == 2 else "quadratic"
    f = lambda ix: cohen_kappa(h[ix], b[ix], categories, weights) - cohen_kappa(h[ix], a[ix], categories, weights)  # noqa: E731
    low, high = _boot(f, len(h), n_resamples, seed)
    return {"value": f(np.arange(len(h))), "low": low, "high": high, "n": len(h)}
