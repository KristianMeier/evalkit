"""Pairwise judging: which of two outputs is better? Asked in both orders to cancel position bias."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from evalkit.llm.base import LLMClient
from evalkit.scorers.base import Score, Scorer
from evalkit.scorers.llm_judge import _fmt, extract_json

PAIRWISE_SYSTEM = (
    "You compare two responses to the same input and decide which better meets the criteria. "
    "Ignore the order in which they are shown and do not reward length. "
    'Answer with a JSON object: {"reasoning": "<short>", "winner": "A" | "B" | "tie"}.'
)

PAIRWISE_SCHEMA = {
    "type": "object",
    "properties": {"reasoning": {"type": "string"}, "winner": {"type": "string", "enum": ["A", "B", "tie"]}},
    "required": ["reasoning", "winner"],
    "additionalProperties": False,
}


@dataclass
class PairwiseResult:
    winner: str            # "a", "b" or "tie"
    consistent: bool       # both orders agreed
    reasons: tuple[str, str]

    @property
    def score_a(self) -> float:
        return {"a": 1.0, "b": 0.0, "tie": 0.5}[self.winner]


class PairwiseJudge:
    def __init__(self, client: LLMClient, model: str, criteria: str = "Which response is more helpful, correct and on point?", **params: Any):
        self.client, self.model, self.criteria, self.params = client, model, criteria, params

    def _prompt(self, input: Any, first: Any, second: Any) -> str:
        return (f"# Criteria\n{self.criteria}\n\n# Input\n<input>\n{_fmt(input)}\n</input>\n\n"
                f"# Response A\n<response_a>\n{_fmt(first)}\n</response_a>\n\n# Response B\n<response_b>\n{_fmt(second)}\n</response_b>")

    async def _ask(self, input, first, second) -> tuple[str, str]:
        reply = await self.client.complete([{"role": "user", "content": self._prompt(input, first, second)}], model=self.model,
                                           system=PAIRWISE_SYSTEM, json_schema=PAIRWISE_SCHEMA, **self.params)
        data = extract_json(reply)
        winner = str(data.get("winner", "tie")).strip().upper()
        return {"A": "A", "B": "B"}.get(winner, "tie"), str(data.get("reasoning", ""))

    async def compare(self, input: Any, a: Any, b: Any) -> PairwiseResult:
        (w1, r1), (w2, r2) = await asyncio.gather(self._ask(input, a, b), self._ask(input, b, a))
        first = {"A": "a", "B": "b", "tie": "tie"}[w1]    # a shown first
        second = {"A": "b", "B": "a", "tie": "tie"}[w2]   # b shown first
        if first == second:
            return PairwiseResult(first, True, (r1, r2))
        # Disagreement between orders = position bias or a close call: call it a tie.
        return PairwiseResult("tie", False, (r1, r2))


class PairwiseScorer(Scorer):
    """Scores an output by comparing it with a reference: `expected`, or a baseline output per example id.

    1 = better than the reference, 0.5 = tie (or orders disagreed), 0 = worse.
    """

    def __init__(self, judge: PairwiseJudge, *, baseline: dict[str, Any] | None = None, name: str = "pairwise"):
        self.judge, self.baseline, self.name = judge, baseline, name

    async def score_example(self, example, output) -> Score:
        ref = self.baseline.get(example.id) if self.baseline is not None else example.expected
        return await self._score(example.input, output, ref)

    async def ascore(self, input, output, expected=None) -> Score:
        return await self._score(input, output, expected)

    async def _score(self, input, output, ref) -> Score:
        if ref is None:
            return Score(None, "nothing to compare against")
        res = await self.judge.compare(input, output, ref)
        label = {"a": "better than reference", "b": "worse than reference", "tie": "tie"}[res.winner]
        if not res.consistent:
            label += " (orders disagreed: position bias or close call)"
        return Score(res.score_a, label, {"consistent": res.consistent, "reasons": list(res.reasons)})
