"""Scorer interface: (input, output, expected) -> Score in [0, 1] with a reason."""

from __future__ import annotations

import inspect
from abc import ABC
from dataclasses import dataclass, field
from typing import Any

from evalkit.core.dataset import Example


@dataclass
class Score:
    value: float | None  # None = could not be scored (left out of averages)
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.value is not None:
            v = float(self.value)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"Score must be in [0, 1], got {v}")
            self.value = v


def coerce_score(result: Any) -> Score:
    """Accept Score, bool, number, (number, reason) or {'score', 'reason'}."""
    if isinstance(result, Score):
        return result
    if isinstance(result, bool):
        return Score(1.0 if result else 0.0)
    if isinstance(result, (int, float)):
        return Score(float(result))
    if isinstance(result, tuple) and len(result) == 2:
        return Score(float(result[0]), str(result[1]))
    if isinstance(result, dict) and "score" in result:
        return Score(float(result["score"]), str(result.get("reason", "")))
    raise TypeError(f"Cannot turn {result!r} into a Score")


class Scorer(ABC):
    name: str = "scorer"

    def score(self, input: Any, output: Any, expected: Any = None) -> Score:
        raise NotImplementedError

    async def ascore(self, input: Any, output: Any, expected: Any = None) -> Score:
        result = self.score(input, output, expected)
        if inspect.isawaitable(result):
            result = await result
        return coerce_score(result)

    async def score_example(self, example: Example, output: Any) -> Score:
        return await self.ascore(example.input, output, example.expected)
