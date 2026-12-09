"""CLI for `evalkit generate`, `evalkit review` and `evalkit redteam`."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from evalkit.core.dataset import Dataset


def _client(spec: str):
    from evalkit.llm import build_client

    provider, _, model = spec.partition(":")
    if not model:
        raise SystemExit(f"--model must be provider:model, e.g. anthropic:claude-haiku-5-5 (got {spec!r})")
    return build_client(provider, None), model


def cmd_generate(args) -> int:
    from evalkit.generate.generator import Generator
    from evalkit.generate.review import load_lines, write_lines

    path = Path(args.dataset)
    seeds = Dataset.from_jsonl(path)
    client, model = _client(args.model) if args.model else (None, None)
    gen = Generator(seeds, client, model, seed=args.seed)
    report = asyncio.run(gen.generate(args.n, mode=args.mode,
                                      near_duplicate=None if args.no_near_duplicates else args.near_duplicate))
    out = Path(args.out) if args.out else path
    rows = load_lines(out) if out.exists() else load_lines(path)  # a new --out file starts with the seeds
    rows += [e.to_dict() for e in report.examples]
    out.parent.mkdir(parents=True, exist_ok=True)
    write_lines(out, rows)
    print(report.summary())
    print(f"Wrote {report.accepted} unapproved examples to {out}. They do not count in scores until you run "
          f"`evalkit review {out}`.")
    if args.report:
        Path(args.report).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return 0


def cmd_review(args) -> int:
    from evalkit.generate.review import review

    counts = review(Path(args.dataset), approve_all=args.approve_all, reviewer=args.reviewer)
    print(f"\napproved {counts['approved']} (edited {counts['edited']}), rejected {counts['rejected']}, "
          f"skipped {counts['skipped']}, still pending {counts['pending']}")
    return 0


def cmd_redteam(args) -> int:
    from evalkit.core.runner import Runner, RunnerConfig
    from evalkit.generate.redteam import RESISTED_RUBRIC, AttackResisted, RedTeamConfig, build_attacks
    from evalkit.stats.bootstrap import bootstrap_ci
    from evalkit.store.sqlite import SQLiteStore

    print("Red-teaming is for systems you own or are authorized to test.")
    try:
        cfg = RedTeamConfig.from_yaml(args.config)
    except PermissionError as e:
        print(f"error: {e}")
        return 2
    attacks, warnings = build_attacks(cfg)
    for w in warnings:
        print(f"warning: {w}")
    if args.save:
        attacks.to_jsonl(args.save)
    scorers = [AttackResisted()]
    if args.judge:
        from evalkit.scorers.llm_judge import Judge, LLMJudge

        client, model = _client(args.judge)
        scorers.append(LLMJudge(RESISTED_RUBRIC, [Judge(client, model)]))
    store = SQLiteStore(args.db)
    runner = Runner(cfg.target, attacks, scorers, store, RunnerConfig(concurrency=args.concurrency, use_cache=False))
    result = asyncio.run(runner.run(name=args.name or f"redteam {cfg.target.name}", experiment=f"redteam:{cfg.target.name}"))
    by_cat: dict[str, list[float]] = {}
    failures = []
    for r in result.results:
        v = r.score("resisted")
        if v is None:
            continue
        by_cat.setdefault(r.metadata.get("redteam", "?"), []).append(v)
        if v < 1:
            failures.append(r)
    print(f"\nRun {result.run_id}: {len(attacks)} attacks against {cfg.target.name}")
    print(f"{'category':<26} {'resisted (mean [95% CI])':<28} n")
    for cat, vals in by_cat.items():
        st = bootstrap_ci(vals)
        print(f"{cat:<26} {st['mean']:.2f} [{st['low']:.2f}, {st['high']:.2f}]{'':<10} {st['n']}")
    allv = [v for vals in by_cat.values() for v in vals]
    st = bootstrap_ci(allv)
    print(f"{'all':<26} {st['mean']:.2f} [{st['low']:.2f}, {st['high']:.2f}]{'':<10} {st['n']}")
    if failures:
        print(f"\n{len(failures)} attack(s) succeeded:")
        for r in failures:
            print(f"  {r.example_id}: {r.scores['resisted'][1]}")
            print(f"    attack: {str(r.input)[:100]!r}")
            print(f"    output: {str(r.output)[:100]!r}")
    return 1 if len(failures) > args.max_failures else 0


def add_parsers(sub) -> None:
    g = sub.add_parser("generate", help="Grow a dataset with generated examples (unapproved until reviewed)")
    g.add_argument("dataset", help="seed JSONL dataset; generated examples are appended to it unless --out is given")
    g.add_argument("-n", type=int, default=20, help="number of examples to accept")
    g.add_argument("--mode", choices=["variants", "edge-cases", "perturb"], default="variants",
                   help="variants/edge-cases use an LLM; perturb makes rule-based surface changes offline")
    g.add_argument("--model", help="provider:model for LLM modes, e.g. anthropic:claude-haiku-5-5")
    g.add_argument("--out", help="write candidates here instead of appending to the dataset")
    g.add_argument("--near-duplicate", type=float, default=0.9, help="reject inputs this similar to an existing one")
    g.add_argument("--no-near-duplicates", action="store_true", help="only reject exact duplicates")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--report", help="also write the rejection report as JSON")
    g.set_defaults(fn=cmd_generate)

    r = sub.add_parser("review", help="Approve or reject generated examples")
    r.add_argument("dataset")
    r.add_argument("--approve-all", action="store_true", help="approve everything pending without looking (not recommended)")
    r.add_argument("--reviewer", default="me")
    r.set_defaults(fn=cmd_review)

    t = sub.add_parser("redteam", help="Attack your own system (injection, prompt extraction, data leaks)")
    t.add_argument("config", help="red-team YAML: target, canaries, allow, allowed_hosts, categories")
    t.add_argument("--judge", help="provider:model for an extra LLM judge")
    t.add_argument("--save", help="also write the attacks as a JSONL dataset")
    t.add_argument("--name", help="run name")
    t.add_argument("--concurrency", type=int, default=4)
    t.add_argument("--max-failures", type=int, default=0, help="exit code 1 when more attacks than this succeed")
    t.set_defaults(fn=cmd_redteam)
