"""Scorers and the registry used by YAML configs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from evalkit.scorers.base import Score, Scorer, coerce_score
from evalkit.scorers.exact import Contains, ExactMatch, NumericTolerance

_REGISTRY: dict[str, Callable[[dict[str, Any], Path], Scorer]] = {}


def register(type_name: str):
    def deco(builder):
        _REGISTRY[type_name] = builder
        return builder
    return deco


def _kwargs(spec: dict[str, Any], *drop: str) -> dict[str, Any]:
    return {k: v for k, v in spec.items() if k not in ("type", *drop)}


register("exact")(lambda spec, base: ExactMatch(**_kwargs(spec)))
register("contains")(lambda spec, base: Contains(**_kwargs(spec)))
register("numeric")(lambda spec, base: NumericTolerance(**_kwargs(spec)))


def build_scorer(spec: dict[str, Any] | str, base_dir: Path) -> Scorer:
    if isinstance(spec, str):
        spec = {"type": spec}
    kind = spec.get("type")
    if kind not in _REGISTRY:
        raise ValueError(f"Unknown scorer type {kind!r}. Known: {sorted(_REGISTRY)}")
    return _REGISTRY[kind](spec, base_dir)


__all__ = ["Score", "Scorer", "coerce_score", "ExactMatch", "Contains", "NumericTolerance", "build_scorer", "register"]
