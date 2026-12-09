"""User-defined scorers from plain Python functions."""

from __future__ import annotations

import inspect
from typing import Any, Callable

from evalkit.scorers.base import Score, Scorer, coerce_score


class FunctionScorer(Scorer):
    def __init__(self, fn: Callable[..., Any], name: str | None = None):
        self.fn = fn
        self.name = name or fn.__name__
        params = inspect.signature(fn).parameters
        self._n_args = len([p for p in params.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])

    async def ascore(self, input, output, expected=None) -> Score:
        if self._n_args >= 3:
            args = (input, output, expected)
        elif self._n_args == 2:
            args = (output, expected)
        else:
            args = (output,)
        result = self.fn(*args)
        if inspect.isawaitable(result):
            result = await result
        return coerce_score(result)


def scorer(fn: Callable[..., Any] | None = None, *, name: str | None = None):
    """Decorator that turns a function into a Scorer.

    The function takes `(input, output, expected)`, `(output, expected)` or `(output)`, sync or async,
    and returns a bool, a number in [0, 1], `(number, reason)`, `{'score', 'reason'}` or a `Score`.

        @scorer
        def short_enough(output):
            return len(output) < 280
    """
    if fn is None:
        return lambda f: FunctionScorer(f, name=name)
    return FunctionScorer(fn, name=name)
