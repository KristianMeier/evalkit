"""LLM-as-judge with a YAML rubric, structured output and optional majority vote across judges."""

from __future__ import annotations

import asyncio
import json
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import yaml

from evalkit.core.dataset import canonical_json
from evalkit.llm.base import LLMClient
from evalkit.scorers.base import Score, Scorer


@dataclass
class Rubric:
    """What the judge grades against.

    YAML:
        name: correctness
        criteria: |
          Is the answer factually correct and does it answer the question?
        scale: [1, 5]          # integer scale, or "binary" (pass/fail)
        reference: optional    # required | optional | none - whether `expected` is shown
        context_field: context # optional: input field with retrieved context (reference-free grading)
        levels:                # optional anchors for each score
          1: Wrong or off-topic
          5: Fully correct
    """

    name: str
    criteria: str
    scale: tuple[int, int] | str = (1, 5)
    reference: str = "optional"
    context_field: str | None = None
    levels: dict[int, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Rubric":
        scale = d.get("scale", [1, 5])
        if scale != "binary":
            lo, hi = int(scale[0]), int(scale[1])
            if hi <= lo:
                raise ValueError("scale must be [low, high] with high > low")
            scale = (lo, hi)
        if d.get("reference", "optional") not in ("required", "optional", "none"):
            raise ValueError("reference must be required, optional or none")
        return cls(name=d.get("name", "llm_judge"), criteria=d["criteria"].strip(), scale=scale,
                   reference=d.get("reference", "optional"), context_field=d.get("context_field"),
                   levels={int(k): str(v) for k, v in (d.get("levels") or {}).items()})

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Rubric":
        return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    @property
    def binary(self) -> bool:
        return self.scale == "binary"

    def normalize(self, raw: Any) -> float:
        if self.binary:
            if isinstance(raw, str):
                return 1.0 if raw.strip().lower() in ("pass", "yes", "true", "1") else 0.0
            return 1.0 if raw else 0.0
        lo, hi = self.scale
        v = min(hi, max(lo, int(round(float(raw)))))
        return (v - lo) / (hi - lo)

    def json_schema(self) -> dict:
        score = {"type": "string", "enum": ["pass", "fail"]} if self.binary else {"type": "integer"}
        return {
            "type": "object",
            "properties": {"reasoning": {"type": "string"}, "score": score},
            "required": ["reasoning", "score"],
            "additionalProperties": False,
        }


JUDGE_SYSTEM = (
    "You are an impartial evaluator. Grade the response strictly against the rubric. "
    "Judge only what is asked; do not reward length or confident tone. "
    'Answer with a JSON object: {"reasoning": "<one short paragraph>", "score": <score>}.'
)


def _fmt(v: Any) -> str:
    return v if isinstance(v, str) else canonical_json(v)


def build_judge_prompt(rubric: Rubric, input: Any, output: Any, expected: Any = None) -> str:
    parts = [f"# Rubric: {rubric.name}\n{rubric.criteria}"]
    if rubric.binary:
        parts.append('Score: "pass" or "fail".')
    else:
        lo, hi = rubric.scale
        parts.append(f"Score: an integer from {lo} (worst) to {hi} (best).")
    if rubric.levels:
        parts.append("\n".join(f"- {k}: {v}" for k, v in sorted(rubric.levels.items())))
    task_input = input
    if rubric.context_field and isinstance(input, dict) and rubric.context_field in input:
        parts.append(f"# Context the response may rely on\n<context>\n{_fmt(input[rubric.context_field])}\n</context>")
        task_input = {k: v for k, v in input.items() if k != rubric.context_field}
    parts.append(f"# Input\n<input>\n{_fmt(task_input)}\n</input>")
    if rubric.reference != "none" and expected is not None:
        parts.append(f"# Reference answer\n<reference>\n{_fmt(expected)}\n</reference>")
    parts.append(f"# Response to grade\n<response>\n{_fmt(output)}\n</response>")
    return "\n\n".join(parts)


_JSON_OBJ = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str) -> dict[str, Any]:
    """The JSON object in a model reply, tolerating fences and surrounding prose."""
    m = _JSON_OBJ.search(text or "")
    if not m:
        raise ValueError(f"reply has no JSON object: {(text or '')[:200]!r}")
    return json.loads(m.group(0))


def parse_judgement(text: str) -> dict[str, Any]:
    """Parse `{"reasoning", "score"}` from a judge reply."""
    data = extract_json(text)
    if "score" not in data:
        raise ValueError(f"judge reply has no 'score': {data!r}")
    return data


@dataclass
class Judge:
    client: LLMClient
    model: str
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.client.provider}:{self.model}"


class LLMJudge(Scorer):
    """Grades an output against a rubric with one or more judge models.

    With several judges, `aggregation='majority'` takes the most common score (ties -> median);
    `'mean'` averages the normalized scores. Every judge's score and reasoning is kept in `details`.
    """

    def __init__(self, rubric: Rubric | dict | str | Path, judges: Sequence[Judge], *, aggregation: str = "majority", name: str | None = None):
        if isinstance(rubric, (str, Path)):
            rubric = Rubric.from_yaml(rubric)
        elif isinstance(rubric, dict):
            rubric = Rubric.from_dict(rubric)
        if not judges:
            raise ValueError("LLMJudge needs at least one judge")
        if aggregation not in ("majority", "mean"):
            raise ValueError("aggregation must be 'majority' or 'mean'")
        self.rubric, self.judges, self.aggregation = rubric, list(judges), aggregation
        self.name = name or rubric.name

    async def _one(self, judge: Judge, prompt: str) -> tuple[float, Any, str]:
        reply = await judge.client.complete([{"role": "user", "content": prompt}], model=judge.model, system=JUDGE_SYSTEM,
                                            json_schema=self.rubric.json_schema(), **judge.params)
        data = parse_judgement(reply)
        return self.rubric.normalize(data["score"]), data["score"], str(data.get("reasoning", ""))

    async def ascore(self, input, output, expected=None) -> Score:
        if self.rubric.reference == "required" and expected is None:
            return Score(None, "rubric requires a reference answer")
        prompt = build_judge_prompt(self.rubric, input, output, expected)
        votes = await asyncio.gather(*(self._one(j, prompt) for j in self.judges))
        values = [v for v, _, _ in votes]
        if self.aggregation == "mean" or len(values) == 1:
            value = statistics.fmean(values)
        else:
            counts = Counter(values).most_common()
            top = [v for v, c in counts if c == counts[0][1]]
            value = top[0] if len(top) == 1 else statistics.median(values)
        details = {"judges": [{"judge": j.label, "raw": raw, "score": v, "reasoning": r} for j, (v, raw, r) in zip(self.judges, votes)]}
        if len(votes) == 1:
            reason = votes[0][2]
        else:
            agreeing = [r for v, _, r in votes if v == value]
            reason = f"{len(agreeing)}/{len(votes)} judges agree. " + (agreeing[0] if agreeing else votes[0][2])
        return Score(value, reason, details)
