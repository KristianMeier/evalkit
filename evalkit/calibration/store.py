"""Calibration sets in the evalkit SQLite database."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from typing import Any

from evalkit.core.dataset import canonical_json, short_hash
from evalkit.scorers.llm_judge import LLMJudge, Rubric
from evalkit.store.sqlite import SQLiteStore, _dumps, _loads, now


def rubric_to_dict(r: Rubric) -> dict[str, Any]:
    d = dataclasses.asdict(r)
    d["scale"] = "binary" if r.binary else list(r.scale)
    d["levels"] = {str(k): v for k, v in (r.levels or {}).items()}
    return d


def rubric_hash(r: Rubric) -> str:
    return short_hash(canonical_json(rubric_to_dict(r)))


def categories(r: Rubric) -> list[float]:
    return [0.0, 1.0] if r.binary else [float(x) for x in range(r.scale[0], r.scale[1] + 1)]


def to_raw(r: Rubric, value: float | None) -> float | None:
    """Normalized [0, 1] judge score back to the rubric's scale (median ties round half up)."""
    if value is None:
        return None
    if r.binary:
        return 1.0 if value >= 0.5 else 0.0
    lo, hi = r.scale
    return float(int(lo + value * (hi - lo) + 0.5))


class CalibrationStore:
    def __init__(self, store: SQLiteStore):
        self.store = store
        self.conn = store.conn

    # ---- sets, rubrics, items ---------------------------------------------------------------

    def create_set(self, name: str, rubric: Rubric, items: list[dict[str, Any]], replace: bool = False) -> int:
        if self.conn.execute("SELECT 1 FROM calib_sets WHERE name=?", (name,)).fetchone():
            if not replace:
                raise ValueError(f"calibration set {name!r} exists (use --replace to start over; ratings are lost)")
            self.conn.execute("DELETE FROM calib_human WHERE set_name=?", (name,))
            self.conn.execute("DELETE FROM calib_judge WHERE set_name=?", (name,))
            self.conn.execute("DELETE FROM calib_items WHERE set_name=?", (name,))
            self.conn.execute("DELETE FROM calib_rubrics WHERE set_name=?", (name,))
            self.conn.execute("DELETE FROM calib_sets WHERE name=?", (name,))
        ids = [str(it["id"]) for it in items]
        if len(set(ids)) != len(ids):
            raise ValueError("item ids must be unique")
        h = rubric_hash(rubric)
        self.conn.execute("INSERT INTO calib_sets VALUES (?,?,?)", (name, h, now()))
        self.add_rubric(name, rubric, make_current=False)
        for pos, it in enumerate(items):
            if "output" not in it:
                raise ValueError(f"item {it['id']!r} has no output to grade")
            self.conn.execute("INSERT INTO calib_items VALUES (?,?,?,?,?,?,?)",
                              (name, str(it["id"]), pos, _dumps(it.get("input")), _dumps(it["output"]),
                               _dumps(it.get("expected")), _dumps(it.get("metadata") or {})))
        self.conn.commit()
        return len(items)

    def add_rubric(self, set_name: str, rubric: Rubric, make_current: bool = True) -> str:
        h = rubric_hash(rubric)
        self.conn.execute("INSERT OR IGNORE INTO calib_rubrics VALUES (?,?,?,?)",
                          (set_name, h, json.dumps(rubric_to_dict(rubric)), now()))
        if make_current:
            self.conn.execute("UPDATE calib_sets SET rubric_hash=? WHERE name=?", (h, set_name))
        self.conn.commit()
        return h

    def sets(self) -> list[dict[str, Any]]:
        out = []
        for r in self.conn.execute("SELECT * FROM calib_sets ORDER BY created_at DESC"):
            n = self.conn.execute("SELECT COUNT(*) FROM calib_items WHERE set_name=?", (r["name"],)).fetchone()[0]
            rated = self.conn.execute("SELECT COUNT(DISTINCT item_id) FROM calib_human WHERE set_name=?", (r["name"],)).fetchone()[0]
            out.append({"name": r["name"], "items": n, "rated": rated, "created_at": r["created_at"]})
        return out

    def get_set(self, name: str) -> dict[str, Any]:
        r = self.conn.execute("SELECT * FROM calib_sets WHERE name=?", (name,)).fetchone()
        if r is None:
            raise KeyError(name)
        return {"name": name, "rubric_hash": r["rubric_hash"], "rubric": self.rubric(name, r["rubric_hash"]),
                "created_at": r["created_at"]}

    def rubric(self, set_name: str, h: str) -> Rubric:
        r = self.conn.execute("SELECT rubric FROM calib_rubrics WHERE set_name=? AND rubric_hash=?", (set_name, h)).fetchone()
        if r is None:
            raise KeyError(h)
        return Rubric.from_dict(json.loads(r["rubric"]))

    def rubric_versions(self, set_name: str) -> list[tuple[str, str]]:
        return [(r["rubric_hash"], r["created_at"]) for r in
                self.conn.execute("SELECT rubric_hash, created_at FROM calib_rubrics WHERE set_name=? ORDER BY created_at, rowid", (set_name,))]

    def items(self, set_name: str) -> list[dict[str, Any]]:
        return [{"id": r["item_id"], "position": r["position"], "input": _loads(r["input"]), "output": _loads(r["output"]),
                 "expected": _loads(r["expected"]), "metadata": _loads(r["metadata"])}
                for r in self.conn.execute("SELECT * FROM calib_items WHERE set_name=? ORDER BY position", (set_name,))]

    # ---- human ratings -------------------------------------------------------------------------

    def rate(self, set_name: str, item_id: str, raw: float, rater: str = "me", note: str = "") -> None:
        rub = self.get_set(set_name)["rubric"]
        if float(raw) not in categories(rub):
            raise ValueError(f"rating {raw} is not on the rubric's scale {categories(rub)}")
        self.conn.execute("INSERT OR REPLACE INTO calib_human VALUES (?,?,?,?,?,?)",
                          (set_name, item_id, rater, float(raw), note, now()))
        self.conn.commit()

    def human(self, set_name: str, rater: str | None = None) -> dict[str, dict[str, tuple[float, str]]]:
        """{item_id: {rater: (raw, note)}}"""
        q, args = "SELECT * FROM calib_human WHERE set_name=?", [set_name]
        if rater:
            q += " AND rater=?"
            args.append(rater)
        out: dict[str, dict[str, tuple[float, str]]] = {}
        for r in self.conn.execute(q, args):
            out.setdefault(r["item_id"], {})[r["rater"]] = (r["raw"], r["note"] or "")
        return out

    def raters(self, set_name: str) -> list[str]:
        return [r[0] for r in self.conn.execute("SELECT DISTINCT rater FROM calib_human WHERE set_name=? ORDER BY rater", (set_name,))]

    def next_unrated(self, set_name: str, rater: str = "me", after: int = -1) -> dict[str, Any] | None:
        rated = set(self.human(set_name, rater))
        items = self.items(set_name)
        for it in items[after + 1:] + items[: after + 1]:
            if it["id"] not in rated:
                return it
        return None

    # ---- judge -----------------------------------------------------------------------------

    async def run_judge(self, set_name: str, judge: LLMJudge, concurrency: int = 4, force: bool = False) -> tuple[str, int]:
        """Grade every item with `judge` (its rubric becomes the set's current version). Returns (rubric hash, n judged)."""
        h = self.add_rubric(set_name, judge.rubric)
        label = judge_label(judge)
        done = {r[0] for r in self.conn.execute(
            "SELECT item_id FROM calib_judge WHERE set_name=? AND rubric_hash=? AND judge=? AND raw IS NOT NULL", (set_name, h, label))}
        todo = [it for it in self.items(set_name) if force or it["id"] not in done]
        sem = asyncio.Semaphore(concurrency)

        async def one(it):
            async with sem:
                try:
                    s = await judge.ascore(it["input"], it["output"], it["expected"])
                    raw, reason, details = to_raw(judge.rubric, s.value), s.reason, s.details
                except Exception as e:
                    raw, reason, details = None, f"judge error: {e}", None
                self.conn.execute("INSERT OR REPLACE INTO calib_judge VALUES (?,?,?,?,?,?,?,?)",
                                  (set_name, it["id"], h, label, raw, reason, _dumps(details), now()))

        await asyncio.gather(*(one(it) for it in todo))
        self.conn.commit()
        return h, len(todo)

    def judge_results(self, set_name: str) -> dict[tuple[str, str], dict[str, dict[str, Any]]]:
        """{(rubric_hash, judge): {item_id: {raw, reasoning, details}}}"""
        out: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
        for r in self.conn.execute("SELECT * FROM calib_judge WHERE set_name=?", (set_name,)):
            out.setdefault((r["rubric_hash"], r["judge"]), {})[r["item_id"]] = {
                "raw": r["raw"], "reasoning": r["reasoning"], "details": _loads(r["details"])}
        return out


def judge_label(judge: LLMJudge) -> str:
    return " + ".join(j.label for j in judge.judges) + (f" ({judge.aggregation})" if len(judge.judges) > 1 else "")
