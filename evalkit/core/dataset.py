"""Datasets: JSONL files with `id`, `input`, optional `expected` and `metadata`, versioned by content hash."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator


def canonical_json(obj: Any) -> str:
    """Deterministic JSON used for hashing and cache keys."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def short_hash(text: str, length: int = 12) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


@dataclass(frozen=True)
class Example:
    id: str
    input: Any
    expected: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Example":
        if "id" not in d or "input" not in d:
            raise ValueError(f"Example needs 'id' and 'input': {d!r}")
        return cls(id=str(d["id"]), input=d["input"], expected=d.get("expected"), metadata=dict(d.get("metadata") or {}))

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "input": self.input}
        if self.expected is not None:
            d["expected"] = self.expected
        if self.metadata:
            d["metadata"] = self.metadata
        return d

    @property
    def counts_in_score(self) -> bool:
        """Generated examples only count once a human has approved them."""
        if self.metadata.get("generated"):
            return bool(self.metadata.get("approved"))
        return True


class Dataset:
    def __init__(self, examples: Iterable[Example | dict[str, Any]], name: str = "dataset", path: str | Path | None = None):
        self.examples: list[Example] = [e if isinstance(e, Example) else Example.from_dict(e) for e in examples]
        self.name = name
        self.path = Path(path) if path else None
        seen: set[str] = set()
        for e in self.examples:
            if e.id in seen:
                raise ValueError(f"Duplicate example id {e.id!r} in dataset {name!r}")
            seen.add(e.id)

    @classmethod
    def from_jsonl(cls, path: str | Path, name: str | None = None) -> "Dataset":
        path = Path(path)
        examples = []
        with path.open(encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    examples.append(Example.from_dict(json.loads(line)))
                except (json.JSONDecodeError, ValueError) as e:
                    raise ValueError(f"{path}:{lineno}: {e}") from e
        return cls(examples, name=name or path.stem, path=path)

    def to_jsonl(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for e in self.examples:
                f.write(json.dumps(e.to_dict(), ensure_ascii=False) + "\n")

    @property
    def hash(self) -> str:
        """Content hash, independent of line order."""
        lines = sorted(canonical_json(e.to_dict()) for e in self.examples)
        return short_hash("\n".join(lines))

    def filter(self, pred: Callable[[Example], bool]) -> "Dataset":
        return Dataset([e for e in self.examples if pred(e)], name=self.name, path=self.path)

    def scored(self) -> "Dataset":
        """The examples that count in the score (unapproved generated examples are left out)."""
        return self.filter(lambda e: e.counts_in_score)

    def __len__(self) -> int:
        return len(self.examples)

    def __iter__(self) -> Iterator[Example]:
        return iter(self.examples)

    def __getitem__(self, example_id: str) -> Example:
        for e in self.examples:
            if e.id == example_id:
                return e
        raise KeyError(example_id)
