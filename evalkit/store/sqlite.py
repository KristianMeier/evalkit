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
