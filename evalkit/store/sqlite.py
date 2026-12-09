"""SQLite storage for runs, per-example results, scores and the target cache."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB = ".evalkit/evalkit.db"

MIGRATIONS = [
    """
    CREATE TABLE runs (
        id TEXT PRIMARY KEY,
        name TEXT,
        experiment TEXT,
        target_name TEXT,
        target_version TEXT,
        dataset_name TEXT,
        dataset_hash TEXT,
        dataset_size INTEGER,
        scorers TEXT,
        config TEXT,
        status TEXT,
        git_sha TEXT,
        created_at TEXT,
        finished_at TEXT
    );
    CREATE INDEX idx_runs_name ON runs(name, created_at);
    CREATE INDEX idx_runs_target ON runs(target_name, created_at);
    CREATE TABLE results (
        run_id TEXT NOT NULL,
        example_id TEXT NOT NULL,
        input TEXT,
        output TEXT,
        expected TEXT,
        metadata TEXT,
        error TEXT,
        latency_ms REAL,
        cached INTEGER,
        attempts INTEGER,
        created_at TEXT,
        PRIMARY KEY (run_id, example_id)
    );
    CREATE TABLE scores (
        run_id TEXT NOT NULL,
        example_id TEXT NOT NULL,
        scorer TEXT NOT NULL,
        value REAL,
        reason TEXT,
        details TEXT,
        PRIMARY KEY (run_id, example_id, scorer)
    );
    CREATE TABLE cache (
        key TEXT PRIMARY KEY,
        output TEXT,
        created_at TEXT
    );
    """,
    """
    CREATE TABLE traces (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        trace_id TEXT NOT NULL,
        span_id TEXT NOT NULL,
        service TEXT,
        name TEXT,
        model TEXT,
        input TEXT,
        output TEXT,
        messages TEXT,
        system TEXT,
        attributes TEXT,
        usage TEXT,
        duration_ms REAL,
        started_at TEXT,
        received_at TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'new',
        added_to TEXT,
        UNIQUE (trace_id, span_id)
    );
    CREATE INDEX idx_traces_received ON traces(received_at);
    CREATE TABLE trace_scores (
        trace_row INTEGER NOT NULL REFERENCES traces(id) ON DELETE CASCADE,
        scorer TEXT NOT NULL,
        value REAL,
        reason TEXT,
        details TEXT,
        scored_at TEXT,
        PRIMARY KEY (trace_row, scorer)
    );
    """,
    """
    CREATE TABLE calib_sets (
        name TEXT PRIMARY KEY,
        rubric_hash TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE TABLE calib_rubrics (
        set_name TEXT NOT NULL REFERENCES calib_sets(name) ON DELETE CASCADE,
        rubric_hash TEXT NOT NULL,
        rubric TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (set_name, rubric_hash)
    );
    CREATE TABLE calib_items (
        set_name TEXT NOT NULL REFERENCES calib_sets(name) ON DELETE CASCADE,
        item_id TEXT NOT NULL,
        position INTEGER NOT NULL,
        input TEXT,
        output TEXT,
        expected TEXT,
        metadata TEXT,
        PRIMARY KEY (set_name, item_id)
    );
    CREATE TABLE calib_human (
        set_name TEXT NOT NULL,
        item_id TEXT NOT NULL,
        rater TEXT NOT NULL,
        raw REAL NOT NULL,
        note TEXT,
        rated_at TEXT NOT NULL,
        PRIMARY KEY (set_name, item_id, rater),
        FOREIGN KEY (set_name, item_id) REFERENCES calib_items(set_name, item_id) ON DELETE CASCADE
    );
    CREATE TABLE calib_judge (
        set_name TEXT NOT NULL,
        item_id TEXT NOT NULL,
        rubric_hash TEXT NOT NULL,
        judge TEXT NOT NULL,
        raw REAL,
        reasoning TEXT,
        details TEXT,
        judged_at TEXT NOT NULL,
        PRIMARY KEY (set_name, item_id, rubric_hash, judge),
        FOREIGN KEY (set_name, item_id) REFERENCES calib_items(set_name, item_id) ON DELETE CASCADE
    );
    """,
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _dumps(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False, default=str)


def _loads(v: str | None) -> Any:
    return None if v is None else json.loads(v)


def git_sha() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass
class RunRecord:
    id: str
    name: str | None
    experiment: str | None
    target_name: str
    target_version: str
    dataset_name: str
    dataset_hash: str
    dataset_size: int
    scorers: list[str]
    config: dict[str, Any]
    status: str
    git_sha: str | None
    created_at: str
    finished_at: str | None


@dataclass
class ResultRecord:
    example_id: str
    input: Any
    output: Any
    expected: Any
    metadata: dict[str, Any]
    error: str | None
    latency_ms: float
    cached: bool
    attempts: int
    scores: dict[str, tuple[float | None, str, dict]] = field(default_factory=dict)

    def score(self, scorer: str) -> float | None:
        s = self.scores.get(scorer)
        return s[0] if s else None


class SQLiteStore:
    def __init__(self, path: str | Path | None = None):
        path = path or os.environ.get("EVALKIT_DB") or DEFAULT_DB
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self._migrate()

    def _migrate(self) -> None:
        version = self.conn.execute("PRAGMA user_version").fetchone()[0]
        for i, sql in enumerate(MIGRATIONS[version:], start=version):
            self.conn.executescript(sql)
            self.conn.execute(f"PRAGMA user_version = {i + 1}")
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # ---- runs -------------------------------------------------------------
    def create_run(self, *, name, experiment, target_name, target_version, dataset_name, dataset_hash, dataset_size, scorers, config) -> str:
        run_id = uuid.uuid4().hex[:10]
        self.conn.execute(
            "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, name, experiment, target_name, target_version, dataset_name, dataset_hash, dataset_size,
             _dumps(scorers), _dumps(config), "running", git_sha(), now(), None),
        )
        self.conn.commit()
        return run_id

    def set_status(self, run_id: str, status: str) -> None:
        finished = now() if status in ("completed", "failed") else None
        self.conn.execute("UPDATE runs SET status=?, finished_at=? WHERE id=?", (status, finished, run_id))
        self.conn.commit()

    def _run_from_row(self, r: sqlite3.Row) -> RunRecord:
        d = dict(r)
        d["scorers"] = _loads(d["scorers"]) or []
        d["config"] = _loads(d["config"]) or {}
        return RunRecord(**d)

    def get_run(self, run_id: str) -> RunRecord:
        r = self.conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if not r:
            raise KeyError(f"No run with id {run_id!r}")
        return self._run_from_row(r)

    def resolve_run(self, ref: str) -> RunRecord:
        """Resolve an id, an id prefix, a run name (latest with that name) or 'latest'."""
        if ref == "latest":
            r = self.conn.execute("SELECT * FROM runs ORDER BY created_at DESC, rowid DESC LIMIT 1").fetchone()
            if r:
                return self._run_from_row(r)
            raise KeyError("No runs stored yet")
        r = self.conn.execute("SELECT * FROM runs WHERE id=?", (ref,)).fetchone()
        if r:
            return self._run_from_row(r)
        rows = self.conn.execute("SELECT * FROM runs WHERE id LIKE ?", (ref + "%",)).fetchall()
        if len(rows) == 1:
            return self._run_from_row(rows[0])
        if len(rows) > 1:
            raise KeyError(f"Run prefix {ref!r} is ambiguous")
        r = self.conn.execute("SELECT * FROM runs WHERE name=? ORDER BY created_at DESC, rowid DESC LIMIT 1", (ref,)).fetchone()
        if r:
            return self._run_from_row(r)
        raise KeyError(f"No run matches {ref!r}")

    def list_runs(self, *, experiment: str | None = None, target: str | None = None, name: str | None = None,
                  status: str | None = None, limit: int = 200) -> list[RunRecord]:
        q, args = "SELECT * FROM runs WHERE 1=1", []
        for col, val in (("experiment", experiment), ("target_name", target), ("name", name), ("status", status)):
            if val:
                q += f" AND {col}=?"
                args.append(val)
        q += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        args.append(limit)
        return [self._run_from_row(r) for r in self.conn.execute(q, args).fetchall()]

    def find_resumable(self, target_version: str, dataset_hash: str, name: str | None) -> RunRecord | None:
        r = self.conn.execute(
            "SELECT * FROM runs WHERE status IN ('running','interrupted') AND target_version=? AND dataset_hash=? "
            "AND (name IS ? OR name=?) ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (target_version, dataset_hash, name, name),
        ).fetchone()
        return self._run_from_row(r) if r else None

    # ---- results ----------------------------------------------------------
    def save_result(self, run_id: str, rec: ResultRecord) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, rec.example_id, _dumps(rec.input), _dumps(rec.output), _dumps(rec.expected), _dumps(rec.metadata),
                 rec.error, rec.latency_ms, int(rec.cached), rec.attempts, now()),
            )
            self.conn.execute("DELETE FROM scores WHERE run_id=? AND example_id=?", (run_id, rec.example_id))
            self.conn.executemany(
                "INSERT INTO scores VALUES (?,?,?,?,?,?)",
                [(run_id, rec.example_id, name, v, reason, _dumps(details)) for name, (v, reason, details) in rec.scores.items()],
            )

    def completed_example_ids(self, run_id: str) -> set[str]:
        rows = self.conn.execute("SELECT example_id FROM results WHERE run_id=? AND error IS NULL", (run_id,)).fetchall()
        return {r[0] for r in rows}

    def load_results(self, run_id: str) -> list[ResultRecord]:
        results: dict[str, ResultRecord] = {}
        for r in self.conn.execute("SELECT * FROM results WHERE run_id=? ORDER BY rowid", (run_id,)):
            results[r["example_id"]] = ResultRecord(
                example_id=r["example_id"], input=_loads(r["input"]), output=_loads(r["output"]), expected=_loads(r["expected"]),
                metadata=_loads(r["metadata"]) or {}, error=r["error"], latency_ms=r["latency_ms"], cached=bool(r["cached"]), attempts=r["attempts"],
            )
        for s in self.conn.execute("SELECT * FROM scores WHERE run_id=?", (run_id,)):
            if s["example_id"] in results:
                results[s["example_id"]].scores[s["scorer"]] = (s["value"], s["reason"] or "", _loads(s["details"]) or {})
        return list(results.values())

    def score_values(self, run_ids: list[str]) -> dict[str, dict[str, list[float]]]:
        """{run_id: {scorer: [values]}} in one query (None values left out)."""
        out: dict[str, dict[str, list[float]]] = {r: {} for r in run_ids}
        if not run_ids:
            return out
        q = f"SELECT run_id, scorer, value FROM scores WHERE value IS NOT NULL AND run_id IN ({','.join('?' * len(run_ids))})"
        for r in self.conn.execute(q, run_ids):
            out[r[0]].setdefault(r[1], []).append(r[2])
        return out

    def result_counts(self, run_ids: list[str]) -> dict[str, tuple[int, int]]:
        """{run_id: (n_results, n_errors)}"""
        out = {r: (0, 0) for r in run_ids}
        if run_ids:
            q = f"SELECT run_id, COUNT(*), SUM(error IS NOT NULL) FROM results WHERE run_id IN ({','.join('?' * len(run_ids))}) GROUP BY run_id"
            for r in self.conn.execute(q, run_ids):
                out[r[0]] = (r[1], r[2] or 0)
        return out

    def experiments(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT experiment, COUNT(*) AS runs, COUNT(DISTINCT target_name) AS targets, MAX(created_at) AS latest "
            "FROM runs WHERE experiment IS NOT NULL GROUP BY experiment ORDER BY latest DESC").fetchall()
        return [dict(r) for r in rows]

    def distinct(self, column: str) -> list[str]:
        if column not in ("experiment", "target_name", "name", "status", "dataset_name"):
            raise ValueError(column)
        return [r[0] for r in self.conn.execute(f"SELECT DISTINCT {column} FROM runs WHERE {column} IS NOT NULL ORDER BY 1")]

    # ---- cache ------------------------------------------------------------
    def cache_get(self, key: str) -> tuple[bool, Any]:
        r = self.conn.execute("SELECT output FROM cache WHERE key=?", (key,)).fetchone()
        return (True, _loads(r[0])) if r else (False, None)

    def cache_set(self, key: str, output: Any) -> None:
        self.conn.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?)", (key, _dumps(output), now()))
        self.conn.commit()

    # ---- online traces ----------------------------------------------------------------------

    def save_trace(self, call, input_value: Any) -> int | None:
        """Store one LLM call. Returns the row id, or None if this span was already received."""
        started = (datetime.fromtimestamp(call.start_ns / 1e9, timezone.utc).isoformat(timespec="seconds")
                   if call.start_ns else None)
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO traces (trace_id, span_id, service, name, model, input, output, messages, system,"
            " attributes, usage, duration_ms, started_at, received_at, status) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (call.trace_id, call.span_id, call.service, call.name, call.model, _dumps(input_value), _dumps(call.output),
             _dumps(call.messages), call.system, _dumps(call.attributes), _dumps(call.usage), call.duration_ms,
             started, now(), "new" if call.has_content else "no_content"))
        self.conn.commit()
        return cur.lastrowid if cur.rowcount else None

    def _trace_from_row(self, r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        for k in ("input", "output", "messages", "attributes", "usage"):
            d[k] = _loads(d[k])
        return d

    def get_trace(self, row_id: int) -> dict[str, Any]:
        r = self.conn.execute("SELECT * FROM traces WHERE id=?", (row_id,)).fetchone()
        if r is None:
            raise KeyError(row_id)
        d = self._trace_from_row(r)
        d["scores"] = self.trace_scores([row_id]).get(row_id, {})
        return d

    def list_traces(self, *, service: str | None = None, status: str | None = None, limit: int = 200,
                    since: str | None = None) -> list[dict[str, Any]]:
        q, args = "SELECT * FROM traces WHERE 1=1", []
        for col, val in (("service", service), ("status", status)):
            if val:
                q += f" AND {col}=?"
                args.append(val)
        if since:
            q += " AND received_at>=?"
            args.append(since)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        rows = [self._trace_from_row(r) for r in self.conn.execute(q, args)]
        scores = self.trace_scores([r["id"] for r in rows])
        for r in rows:
            r["scores"] = scores.get(r["id"], {})
        return rows

    def set_trace_status(self, row_id: int, status: str) -> None:
        self.conn.execute("UPDATE traces SET status=? WHERE id=?", (status, row_id))
        self.conn.commit()

    def save_trace_score(self, row_id: int, scorer: str, value: float | None, reason: str, details: Any) -> None:
        self.conn.execute("INSERT OR REPLACE INTO trace_scores VALUES (?,?,?,?,?,?)",
                          (row_id, scorer, value, reason, _dumps(details), now()))
        self.conn.commit()

    def trace_scores(self, row_ids: list[int]) -> dict[int, dict[str, tuple[float | None, str, Any]]]:
        out: dict[int, dict[str, tuple]] = {}
        if not row_ids:
            return out
        marks = ",".join("?" * len(row_ids))
        for r in self.conn.execute(f"SELECT * FROM trace_scores WHERE trace_row IN ({marks})", row_ids):
            out.setdefault(r["trace_row"], {})[r["scorer"]] = (r["value"], r["reason"] or "", _loads(r["details"]))
        return out

    def online_score_values(self, since: str | None = None) -> dict[str, list[tuple[str, float]]]:
        """{scorer: [(received_at, value), ...]} for scored traces, oldest first."""
        q = ("SELECT s.scorer, t.received_at, s.value FROM trace_scores s JOIN traces t ON t.id = s.trace_row"
             " WHERE s.value IS NOT NULL")
        args: list[Any] = []
        if since:
            q += " AND t.received_at>=?"
            args.append(since)
        out: dict[str, list[tuple[str, float]]] = {}
        for r in self.conn.execute(q + " ORDER BY t.received_at", args):
            out.setdefault(r["scorer"], []).append((r["received_at"], r["value"]))
        return out

    def trace_counts(self) -> dict[str, int]:
        return {r["status"]: r["n"] for r in self.conn.execute("SELECT status, COUNT(*) AS n FROM traces GROUP BY status")}

    def mark_trace_added(self, row_id: int, dataset: str) -> None:
        self.conn.execute("UPDATE traces SET added_to=? WHERE id=?", (dataset, row_id))
        self.conn.commit()
