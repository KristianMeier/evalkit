"""Sample incoming LLM calls and score them with reference-free scorers."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from evalkit.online.genai import LLMCall, extract_llm_calls
from evalkit.online.otlp import Span
from evalkit.scorers import Scorer, build_scorer
from evalkit.scorers.llm_judge import LLMJudge
from evalkit.store.sqlite import SQLiteStore

log = logging.getLogger("evalkit.online")


def sampled(trace_id: str, rate: float) -> bool:
    """Deterministic per trace: every span of a trace gets the same decision, and reruns agree."""
    if rate >= 1:
        return True
    if rate <= 0:
        return False
    h = int(hashlib.sha256(trace_id.encode()).hexdigest()[:8], 16)
    return h / 0x100000000 < rate


@dataclass
class OnlineConfig:
    sample_rate: float = 0.1
    scorers: list[Scorer] = field(default_factory=list)
    dataset: Path | None = None          # where "add to dataset" appends
    context_attribute: str | None = None  # span attribute with retrieved context, for RAG judges
    concurrency: int = 4

    @classmethod
    def from_yaml(cls, path: str | Path) -> "OnlineConfig":
        path = Path(path)
        d = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls.from_dict(d, path.parent)

    @classmethod
    def from_dict(cls, d: dict[str, Any], base_dir: Path = Path(".")) -> "OnlineConfig":
        rate = float(d.get("sample_rate", 0.1))
        if not 0 <= rate <= 1:
            raise ValueError("sample_rate must be between 0 and 1")
        scorers = [build_scorer(s, base_dir) for s in d.get("scorers", [])]
        for s in scorers:
            if isinstance(s, LLMJudge) and s.rubric.reference == "required":
                raise ValueError(f"scorer {s.name!r}: online traces have no expected answer; "
                                 "use a rubric with `reference: none` (or optional)")
        ds = d.get("dataset")
        return cls(sample_rate=rate, scorers=scorers, dataset=(base_dir / ds).resolve() if ds else None,
                   context_attribute=d.get("context_attribute"), concurrency=int(d.get("concurrency", 4)))


class OnlineEvaluator:
    def __init__(self, store: SQLiteStore, config: OnlineConfig | None = None):
        self.store = store
        self.config = config or OnlineConfig(sample_rate=0)
        self._sem = asyncio.Semaphore(self.config.concurrency)

    def ingest(self, spans: list[Span]) -> tuple[list[int], list[tuple[int, LLMCall]]]:
        """Store the LLM calls among `spans`. Returns (new row ids, those chosen for scoring)."""
        new, to_score = [], []
        for call in extract_llm_calls(spans):
            row = self.store.save_trace(call, call.eval_input(self.config.context_attribute))
            if row is None:
                continue  # duplicate export
            new.append(row)
            if not call.has_content:
                continue
            if self.config.scorers and sampled(call.trace_id, self.config.sample_rate):
                self.store.set_trace_status(row, "queued")
                to_score.append((row, call))
            else:
                self.store.set_trace_status(row, "not_sampled")
        return new, to_score

    async def score(self, row: int, call: LLMCall) -> None:
        async with self._sem:
            inp = call.eval_input(self.config.context_attribute)
            failed = False
            for s in self.config.scorers:
                try:
                    res = await s.ascore(inp, call.output, None)
                    self.store.save_trace_score(row, s.name, res.value, res.reason, res.details)
                except Exception as e:  # a scorer outage must not lose the trace
                    failed = True
                    log.warning("online scorer %s failed on trace row %s: %s", s.name, row, e)
                    self.store.save_trace_score(row, s.name, None, f"scorer error: {e}", None)
            self.store.set_trace_status(row, "error" if failed else "scored")

    async def score_all(self, items: list[tuple[int, LLMCall]]) -> None:
        await asyncio.gather(*(self.score(r, c) for r, c in items))

    async def score_trace_row(self, row: int) -> None:
        """Score (or re-score) a stored trace on demand, ignoring the sample rate."""
        t = self.store.get_trace(row)
        call = LLMCall(trace_id=t["trace_id"], span_id=t["span_id"], name=t["name"], service=t["service"],
                       model=t["model"], operation=None, messages=t["messages"] or [], output=t["output"],
                       attributes=t["attributes"] or {})
        await self.score(row, call)


def append_to_dataset(path: Path, example: dict[str, Any]) -> None:
    """Append one example to a JSONL dataset, refusing a duplicate id."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and json.loads(line).get("id") == example["id"]:
                raise ValueError(f"{path.name} already has an example with id {example['id']!r}")
        prefix = "" if path.read_bytes().endswith(b"\n") or path.stat().st_size == 0 else "\n"
    else:
        prefix = ""
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(prefix + json.dumps(example, ensure_ascii=False) + "\n")
