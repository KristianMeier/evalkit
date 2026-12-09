"""`evalkit judge-calibrate`: import items, run a judge on them, report agreement with human ratings."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from evalkit.calibration.report import build_report, format_report
from evalkit.calibration.store import CalibrationStore
from evalkit.llm import build_client
from evalkit.scorers.llm_judge import Judge, LLMJudge, Rubric
from evalkit.store.sqlite import SQLiteStore


def _items_from_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _items_from_run(store: SQLiteStore, ref: str) -> list[dict]:
    run = store.resolve_run(ref)
    return [{"id": r.example_id, "input": r.input, "output": r.output, "expected": r.expected,
             "metadata": {"run": run.id, **(r.metadata or {})}} for r in store.load_results(run.id) if not r.error]


def _parse_judge(spec: str) -> Judge:
    provider, _, model = spec.partition(":")
    if not model:
        raise SystemExit(f"--judge must be provider:model, e.g. anthropic:claude-haiku-5-5 (got {spec!r})")
    return Judge(build_client(provider, None), model)


def cmd_import(args) -> int:
    store = SQLiteStore(args.db)
    items = _items_from_run(store, args.from_run) if args.from_run else _items_from_jsonl(Path(args.items))
    rubric = Rubric.from_yaml(args.rubric)
    n = CalibrationStore(store).create_set(args.name, rubric, items, replace=args.replace)
    print(f"Calibration set {args.name!r}: {n} items, rubric {rubric.name}.")
    print("Rate them blind (you will not see the judge's scores) in the dashboard:")
    print(f"  evalkit serve   ->   http://127.0.0.1:8765/calibration/{args.name}/rate")
    return 0


def cmd_judge(args) -> int:
    store = SQLiteStore(args.db)
    cs = CalibrationStore(store)
    s = cs.get_set(args.name)
    rubric = Rubric.from_yaml(args.rubric) if args.rubric else s["rubric"]
    judge = LLMJudge(rubric, [_parse_judge(j) for j in args.judge], aggregation=args.aggregation)
    h, n = asyncio.run(cs.run_judge(args.name, judge, concurrency=args.concurrency, force=args.force))
    print(f"Judged {n} items with rubric version {h}.")
    print(format_report(build_report(cs, args.name)))
    return 0


def cmd_report(args) -> int:
    cs = CalibrationStore(SQLiteStore(args.db))
    rep = build_report(cs, args.name, rater=args.rater)
    print(format_report(rep))
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("judge-calibrate", help="Measure how well an LLM judge agrees with your own ratings")
    s = p.add_subparsers(dest="calib_cmd", required=True)

    i = s.add_parser("import", help="Create a calibration set from a JSONL file or a run's outputs")
    i.add_argument("name")
    src = i.add_mutually_exclusive_group(required=True)
    src.add_argument("--items", help="JSONL with id, input, output, optional expected")
    src.add_argument("--from-run", help="use the outputs of this run")
    i.add_argument("--rubric", required=True, help="rubric YAML (shown to you while rating)")
    i.add_argument("--replace", action="store_true", help="delete an existing set of the same name, ratings included")
    i.set_defaults(fn=cmd_import)

    j = s.add_parser("judge", help="Grade every item with a judge; a changed rubric is stored as a new version")
    j.add_argument("name")
    j.add_argument("--judge", action="append", required=True, help="provider:model, repeat for several judges")
    j.add_argument("--rubric", help="rubric YAML; defaults to the set's current rubric")
    j.add_argument("--aggregation", default="majority", choices=["majority", "mean"])
    j.add_argument("--concurrency", type=int, default=4)
    j.add_argument("--force", action="store_true", help="re-grade items already graded with this rubric and judge")
    j.set_defaults(fn=cmd_judge)

    r = s.add_parser("report", help="Kappa, correlation, bias and disagreements, each with a 95% CI")
    r.add_argument("name")
    r.add_argument("--rater", help="whose ratings to use (default: the rater with most ratings)")
    r.set_defaults(fn=cmd_report)


if __name__ == "__main__":  # pragma: no cover
    sys.exit("use `evalkit judge-calibrate`")
