"""Command line: evalkit run | list | show | compare."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

from evalkit.core.config import load_config
from evalkit.core.runner import Runner
from evalkit.store.sqlite import SQLiteStore


def _print_run_summary(store: SQLiteStore, run_id: str, result=None) -> None:
    from evalkit.report import run_summary_text

    print(run_summary_text(store, run_id, result))


def cmd_run(args) -> int:
    cfg = load_config(args.config)
    if args.no_cache:
        cfg.runner.use_cache = False
    if args.concurrency:
        cfg.runner.concurrency = args.concurrency
    store = SQLiteStore(args.db or cfg.db)
    done = 0
    total = len(cfg.dataset.scored())

    def progress(_rec):
        nonlocal done
        done += 1
        if not args.quiet and sys.stderr.isatty():
            print(f"\r  {done}/{total}", end="", file=sys.stderr, flush=True)

    runner = Runner(cfg.target, cfg.dataset, cfg.scorers, store, cfg.runner, on_result=progress)
    resume = True if args.resume == "auto" else args.resume
    try:
        result = asyncio.run(runner.run(name=args.name or cfg.name, experiment=cfg.experiment, resume=resume,
                                        config_dict=cfg.raw, force=args.force))
    except KeyboardInterrupt:
        print(f"\nInterrupted. Resume with: evalkit run {args.config} --resume {runner._run_id}", file=sys.stderr)
        return 130
    if not args.quiet and sys.stderr.isatty():
        print(file=sys.stderr)
    _print_run_summary(store, result.run_id, result)
    return 0


def cmd_list(args) -> int:
    store = SQLiteStore(args.db)
    runs = store.list_runs(experiment=args.experiment, target=args.target, name=args.name, limit=args.limit)
    if not runs:
        print("No runs.")
        return 0
    print(f"{'id':<11} {'created':<20} {'status':<11} {'name':<22} {'target':<24} {'dataset'}")
    for r in runs:
        print(f"{r.id:<11} {r.created_at[:19]:<20} {r.status:<11} {(r.name or '-')[:22]:<22} {r.target_name[:24]:<24} "
              f"{r.dataset_name}@{r.dataset_hash[:7]} ({r.dataset_size})")
    return 0


def cmd_show(args) -> int:
    store = SQLiteStore(args.db)
    run = store.resolve_run(args.run)
    _print_run_summary(store, run.id)
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    from evalkit.dashboard.app import create_app
    from evalkit.online.evaluator import OnlineConfig

    online = OnlineConfig.from_yaml(args.online) if args.online else None
    print(f"evalkit dashboard on http://{args.host}:{args.port}  (db: {args.db or 'default'})")
    print(f"OTLP/HTTP traces: http://{args.host}:{args.port}/v1/traces"
          + (f"  (scoring {online.sample_rate:.0%} with {', '.join(s.name for s in online.scorers)})" if online and online.scorers else ""))
    uvicorn.run(create_app(args.db, online=online), host=args.host, port=args.port, log_level="warning")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="evalkit", description="Evaluate prompts, models and LLM systems against datasets.")
    p.add_argument("--db", help="SQLite file (default: $EVALKIT_DB or .evalkit/evalkit.db)")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Run a config and store the run")
    r.add_argument("config")
    r.add_argument("--name", help="Run name (overrides config)")
    r.add_argument("--resume", nargs="?", const="auto", help="Resume an interrupted run (id, or latest matching run)")
    r.add_argument("--force", action="store_true", help="Resume even if target or dataset changed")
    r.add_argument("--no-cache", action="store_true")
    r.add_argument("--concurrency", type=int)
    r.add_argument("-q", "--quiet", action="store_true")
    r.set_defaults(fn=cmd_run)

    ls = sub.add_parser("list", help="List stored runs")
    ls.add_argument("--experiment")
    ls.add_argument("--target")
    ls.add_argument("--name")
    ls.add_argument("--limit", type=int, default=50)
    ls.set_defaults(fn=cmd_list)

    s = sub.add_parser("show", help="Summary of one run")
    s.add_argument("run", help="Run id, id prefix, run name or 'latest'")
    s.set_defaults(fn=cmd_show)

    sv = sub.add_parser("serve", help="Open the dashboard")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8765)
    sv.add_argument("--online", metavar="CONFIG", help="online eval config: sample_rate, scorers, dataset")
    sv.set_defaults(fn=cmd_serve)

    from evalkit.calibration.cli import add_parser as add_calibration_parser
    add_calibration_parser(sub)

    from evalkit.generate.cli import add_parsers as add_generate_parsers
    add_generate_parsers(sub)

    try:
        from evalkit.compare import add_compare_parser
        add_compare_parser(sub)
    except ImportError:
        pass
    return p


def _fix_console_encoding() -> None:
    # Windows consoles default to a legacy code page; reports contain arrows, CIs etc.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            if stream.isatty():
                stream.reconfigure(errors="replace")
            else:
                stream.reconfigure(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    _fix_console_encoding()
    load_dotenv(Path.cwd() / ".env")
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
