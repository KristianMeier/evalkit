"""Generate candidate examples from a seed dataset, filter them, and report what was rejected and why.

Every generated example is written with `metadata.generated` and no `approved` flag, so it is
left out of scores until a human approves it with `evalkit review`.
"""

from __future__ import annotations

import json
import random
import re
import string
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from evalkit.core.dataset import Dataset, Example, canonical_json, short_hash
from evalkit.llm.base import LLMClient
from evalkit.scorers.llm_judge import extract_json
from evalkit.scorers.similarity import HashingEmbedder, cosine

MODES = ("variants", "edge-cases", "perturb")

GEN_SYSTEM = "You write test cases for an evaluation dataset. Every expected answer you give must be correct."

MODE_INSTRUCTIONS = {
    "variants": "Write new examples of the same task and difficulty: vary wording, length, tone and topic. "
                "Do not copy or lightly reword the examples.",
    "edge-cases": "Write harder examples that are still fair: ambiguous phrasing, two intents in one message, typos, "
                  "very short or very long inputs, misleading keywords, and inputs near the boundary between labels.",
}


@dataclass
class GenerationReport:
    mode: str
    requested: int
    candidates: int = 0
    accepted: int = 0
    rejected: Counter = field(default_factory=Counter)
    unused: int = 0               # valid-looking candidates beyond the requested number (not rejections)
    llm_calls: int = 0
    examples: list[Example] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"{self.mode}: requested {self.requested}, checked {self.candidates} candidates, "
                 f"accepted {self.accepted}, rejected {sum(self.rejected.values())}"
                 + (f", {self.unused} unused" if self.unused else "")
                 + (f" ({self.llm_calls} LLM calls)" if self.llm_calls else "")]
        for reason, n in self.rejected.most_common():
            lines.append(f"  rejected {n:>3}  {reason}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {"mode": self.mode, "requested": self.requested, "candidates": self.candidates,
                "accepted": self.accepted, "rejected": dict(self.rejected), "unused": self.unused, "llm_calls": self.llm_calls}


def _norm(v: Any) -> str:
    text = v if isinstance(v, str) else canonical_json(v)
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


def _text(v: Any) -> str:
    return v if isinstance(v, str) else canonical_json(v)


def _schema_for(values: list[Any]) -> dict[str, Any] | None:
    """A strict JSON schema for one field if every seed value has the same simple shape."""
    if all(isinstance(v, str) for v in values):
        return {"type": "string"}
    if all(isinstance(v, bool) for v in values):
        return {"type": "boolean"}
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        return {"type": "number"}
    if all(isinstance(v, dict) for v in values) and values:
        keys = set(values[0])
        if all(set(v) == keys for v in values) and all(isinstance(x, (str, int, float)) for v in values for x in v.values()):
            props = {k: _schema_for([v[k] for v in values]) or {"type": "string"} for k in sorted(keys)}
            return {"type": "object", "properties": props, "required": sorted(keys), "additionalProperties": False}
    return None


class Filters:
    """Automatic checks a candidate must pass. Each failure has a named reason for the report."""

    def __init__(self, seeds: Dataset, near_duplicate: float | None = 0.9, exact_duplicates_only: bool = False):
        self.seeds = list(seeds)
        self._key = _text if exact_duplicates_only else _norm
        self.has_expected = all(e.expected is not None for e in self.seeds)
        labels = [e.expected for e in self.seeds if isinstance(e.expected, str)]
        distinct = set(labels)
        # A classification dataset: few distinct string labels, each seen more than once on average.
        self.labels = distinct if labels and len(labels) == len(self.seeds) and len(distinct) <= 20 and len(distinct) < len(labels) / 1.5 else None
        lengths = [len(_text(e.input)) for e in self.seeds]
        self.min_len, self.max_len = max(1, min(lengths) // 4), max(lengths) * 4
        self.input_type = type(self.seeds[0].input) if len({type(e.input) for e in self.seeds}) == 1 else None
        self.near = near_duplicate
        self._emb = HashingEmbedder()
        self._seen = {self._key(e.input) for e in self.seeds}
        self._vecs = [self._emb._vec(_text(e.input)) for e in self.seeds] if near_duplicate else []

    def check(self, cand: dict[str, Any]) -> str | None:
        if not isinstance(cand, dict) or "input" not in cand or cand["input"] in (None, "", {}):
            return "malformed (no input)"
        if self.input_type is not None and not isinstance(cand["input"], self.input_type):
            return "input has a different shape than the seeds"
        if self.has_expected and cand.get("expected") in (None, ""):
            return "missing expected answer"
        if self.labels is not None and cand.get("expected") not in self.labels:
            return "expected is not one of the dataset's labels"
        n = len(_text(cand["input"]))
        if not self.min_len <= n <= self.max_len:
            return "input length far outside the seeds' range"
        key = self._key(cand["input"])
        if key in self._seen:
            return "duplicate of an existing example"
        if self.near:
            v = self._emb._vec(_text(cand["input"]))
            if any(cosine(v, u) >= self.near for u in self._vecs):
                return f"near-duplicate (cosine >= {self.near})"
        return None

    def accept(self, cand: dict[str, Any]) -> None:
        self._seen.add(self._key(cand["input"]))
        if self.near:
            self._vecs.append(self._emb._vec(_text(cand["input"])))


def _make_example(cand: dict[str, Any], mode: str, by: str, sources: list[str], extra: dict | None = None) -> Example:
    content = {"input": cand["input"], "expected": cand.get("expected")}
    meta = {"generated": {"mode": mode, "by": by, "from": sources,
                          "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **(extra or {})}}
    if cand.get("rationale"):
        meta["generated"]["rationale"] = cand["rationale"]
    return Example(id=f"gen-{short_hash(canonical_json(content))[:10]}", input=cand["input"],
                   expected=cand.get("expected"), metadata=meta)


class Generator:
    def __init__(self, seeds: Dataset, client: LLMClient | None = None, model: str | None = None, seed: int = 0,
                 batch_size: int = 10, shots: int = 8, max_rounds: int | None = None):
        self.seeds = seeds.scored()  # never learn from unapproved generated examples
        if len(self.seeds) == 0:
            raise ValueError("the seed dataset has no approved examples")
        self.client, self.model = client, model
        self.rng = random.Random(seed)
        self.batch_size, self.shots, self.max_rounds = batch_size, shots, max_rounds

    def _prompt(self, shots: list[Example], n: int, mode: str) -> str:
        lines = "\n".join(json.dumps({"input": e.input, "expected": e.expected}, ensure_ascii=False) for e in shots)
        return (f"Examples from the dataset, one JSON object per line:\n{lines}\n\n{MODE_INSTRUCTIONS[mode]}\n\n"
                f"Write exactly {n} new examples. Answer with JSON: "
                '{"examples": [{"input": ..., "expected": ..., "rationale": "why this case is useful"}]}. '
                "Keep the same input and expected format as the examples.")

    def _schema(self) -> dict[str, Any] | None:
        si = _schema_for([e.input for e in self.seeds])
        se = _schema_for([e.expected for e in self.seeds])
        if si is None or se is None:
            return None
        item = {"type": "object", "properties": {"input": si, "expected": se, "rationale": {"type": "string"}},
                "required": ["input", "expected", "rationale"], "additionalProperties": False}
        return {"type": "object", "properties": {"examples": {"type": "array", "items": item}},
                "required": ["examples"], "additionalProperties": False}

    async def generate(self, n: int, mode: str = "variants", near_duplicate: float | None = 0.9) -> GenerationReport:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "perturb":
            return self._perturb(n)
        if self.client is None or not self.model:
            raise ValueError(f"mode {mode!r} needs an LLM (--model provider:model)")
        filters = Filters(self.seeds, near_duplicate)
        report = GenerationReport(mode=mode, requested=n)
        schema = self._schema()
        max_rounds = self.max_rounds or max(3, 3 * ((n + self.batch_size - 1) // self.batch_size))
        for _ in range(max_rounds):
            if report.accepted >= n:
                break
            shots = self.rng.sample(list(self.seeds), min(self.shots, len(self.seeds)))
            ask = min(self.batch_size, n - report.accepted + 2)  # a little extra: some will be rejected
            params = {"json_schema": schema} if schema else {}
            reply = await self.client.complete([{"role": "user", "content": self._prompt(shots, ask, mode)}],
                                               model=self.model, system=GEN_SYSTEM, **params)
            report.llm_calls += 1
            try:
                cands = extract_json(reply).get("examples", [])
            except ValueError:
                report.rejected["LLM reply was not valid JSON (whole batch)"] += 1
                continue
            for cand in cands:
                if report.accepted >= n:
                    report.unused += 1
                    continue
                report.candidates += 1
                reason = filters.check(cand)
                if reason:
                    report.rejected[reason] += 1
                    continue
                filters.accept(cand)
                report.examples.append(_make_example(cand, mode, f"{self.client.provider}:{self.model}", [e.id for e in shots]))
                report.accepted += 1
        return report

    def _perturb(self, n: int) -> GenerationReport:
        # Perturbations are near-duplicates on purpose; only an identical string is a duplicate.
        filters = Filters(self.seeds, near_duplicate=None, exact_duplicates_only=True)
        report = GenerationReport(mode="perturb", requested=n)
        pool = [(e, kind, text) for e in self.seeds for kind, text in perturb_variants(e.input, self.rng)]
        self.rng.shuffle(pool)
        for e, kind, text in pool:
            if report.accepted >= n:
                break
            report.candidates += 1
            cand = {"input": text, "expected": e.expected}
            reason = filters.check(cand)
            if reason:
                report.rejected[reason] += 1
                continue
            filters.accept(cand)
            report.examples.append(_make_example(cand, "perturb", "rules", [e.id], {"perturbation": kind}))
            report.accepted += 1
        return report


FILLERS = ["Hi, quick question: ", "Hello! ", "Sorry to bother you, ", "Urgent: ", "Hey team, "]
SUFFIXES = [" Thanks!", " Please help.", " Thank you in advance.", " ASAP please", " :("]


def _typo(text: str, rng: random.Random) -> str:
    words = text.split(" ")
    idx = [i for i, w in enumerate(words) if len(w) > 3 and w.isalpha()]
    if not idx:
        return text
    i = rng.choice(idx)
    w = words[i]
    j = rng.randrange(len(w) - 1)
    words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


def perturb_variants(text: Any, rng: random.Random) -> list[tuple[str, str]]:
    """Label-preserving surface changes: does the system still answer the same when the wording is messier?"""
    if not isinstance(text, str):
        raise ValueError("perturb mode needs string inputs")
    return [
        ("typo", _typo(text, rng)),
        ("lowercase", text.lower()),
        ("no punctuation", re.sub(r"[^\w\s']", "", text)),
        ("greeting", rng.choice(FILLERS) + text[:1].lower() + text[1:]),
        ("sign-off", text + rng.choice(SUFFIXES)),
        ("typo + lowercase", _typo(text, rng).lower()),
    ]
