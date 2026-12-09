"""Run the five prompt versions against Claude Haiku 5.5 and write RESULTS.md.

    uv sync --extra anthropic
    # put ANTHROPIC_API_KEY in .env (see .env.example)
    uv run python examples/support-prompt/run_case.py

Cost: 40 questions x 5 versions = 200 answers plus 200 judge calls on claude-haiku-5-5.
Results are cached per (prompt version, question), so a rerun only pays for what changed.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from evalkit.compare import compare_runs
from evalkit.core.config import load_config
from evalkit.core.runner import Runner
from evalkit.stats.bootstrap import bootstrap_ci
from evalkit.store.sqlite import SQLiteStore

HERE = Path(__file__).parent
VERSIONS = ["v1", "v2", "v3", "v4", "v5"]


async def main() -> int:
    load_dotenv(Path.cwd() / ".env")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set. Add it to .env (see .env.example); nothing was run.")
        return 2
    store = SQLiteStore(os.environ.get("EVALKIT_DB"))
    runs = {}
    for v in VERSIONS:
        cfg = load_config(HERE / f"{v}.yaml")
        res = await Runner(cfg.target, cfg.dataset, cfg.scorers, store, cfg.runner).run(name=cfg.name, experiment=cfg.experiment)
        runs[v] = res.run_id
        print(f"{v}: run {res.run_id}, {res.errors} errors")
    scorers = ["quality", "facts_mentioned", "concise"]
    lines = ["# Support-prompt case: measured results", "",
             "Claude Haiku 5.5 answers 40 support questions; the same model judges `quality` with "
             "[support_quality.yaml](../rubrics/support_quality.yaml). Mean [95% bootstrap CI], n = 40.", "",
             "| Version | " + " | ".join(scorers) + " |", "|---|" + "---|" * len(scorers)]
    for v in VERSIONS:
        res = store.load_results(runs[v])
        cells = []
        for s in scorers:
            st = bootstrap_ci([x for r in res if (x := r.score(s)) is not None])
            cells.append(f"{st['mean']:.3f} [{st['low']:.3f}, {st['high']:.3f}]")
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    lines += ["", "## Consecutive versions (paired, B − A)", ""]
    for a, b in zip(VERSIONS, VERSIONS[1:]):
        cmp = compare_runs(store, runs[a], runs[b])
        for sc in cmp.scorers:
            st = sc.stats
            verdict = "REGRESSION" if sc.regression else ("improved" if sc.improvement else "no significant change")
            lines.append(f"- {a} → {b}, {sc.scorer}: {st.diff:+.3f} [{st.low:+.3f}, {st.high:+.3f}], p = {st.p_value:.4f}: {verdict}")
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
