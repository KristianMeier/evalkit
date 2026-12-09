"""`evalkit review`: approve or reject generated examples so they start counting in scores."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def load_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_lines(path: Path, rows: list[dict[str, Any]]) -> None:
    """Atomic rewrite: a crash mid-review never leaves a half-written dataset."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def pending(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if (r.get("metadata") or {}).get("generated") and not r["metadata"].get("approved")]


def review(path: Path, ask: Callable[[str], str] = input, out: Callable[[str], None] = print,
           approve_all: bool = False, reviewer: str = "me") -> dict[str, int]:
    """Walk through unapproved generated examples. Approved ones stay with `approved`; rejected ones are
    moved to `<name>.rejected.jsonl` with the reason, so the decision is kept and not regenerated."""
    rows = load_lines(path)
    todo = pending(rows)
    counts = {"approved": 0, "rejected": 0, "skipped": 0, "edited": 0}
    rejected: list[dict[str, Any]] = []
    stamp = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")  # noqa: E731
    for n, r in enumerate(todo, 1):
        if approve_all:
            r["metadata"]["approved"] = {"by": f"{reviewer} (bulk)", "at": stamp()}
            counts["approved"] += 1
            continue
        g = r["metadata"]["generated"]
        out(f"\n[{n}/{len(todo)}] {r['id']}  ({g.get('mode')}, by {g.get('by')})")
        out(f"  input:    {json.dumps(r['input'], ensure_ascii=False)}")
        out(f"  expected: {json.dumps(r.get('expected'), ensure_ascii=False)}")
        if g.get("rationale"):
            out(f"  why:      {g['rationale']}")
        while True:
            choice = ask("  [a]pprove  [r]eject  [e]dit expected  [s]kip  [q]uit > ").strip().lower()
            if choice in ("a", "r", "e", "s", "q"):
                break
        if choice == "q":
            break
        if choice == "s":
            counts["skipped"] += 1
            continue
        if choice == "e":
            new = ask("  new expected (JSON or plain text) > ").strip()
            try:
                r["expected"] = json.loads(new)
            except ValueError:
                r["expected"] = new
            counts["edited"] += 1
            choice = "a"
        if choice == "a":
            r["metadata"]["approved"] = {"by": reviewer, "at": stamp()}
            counts["approved"] += 1
        else:
            reason = ask("  reason (optional) > ").strip()
            r["metadata"]["rejected"] = {"by": reviewer, "at": stamp(), "reason": reason}
            rejected.append(r)
            counts["rejected"] += 1
    keep = [r for r in rows if r not in rejected]
    write_lines(path, keep)
    if rejected:
        rej_path = path.with_name(path.stem + ".rejected.jsonl")
        with rej_path.open("a", encoding="utf-8", newline="\n") as f:
            for r in rejected:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts["pending"] = len(pending(keep))
    return counts
