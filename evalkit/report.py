"""Text summaries of runs."""

from __future__ import annotations

from evalkit.store.sqlite import SQLiteStore


def scorer_stats(values: list[float]) -> dict:
    from evalkit.stats.bootstrap import bootstrap_ci

    return bootstrap_ci(values)


def run_summary_text(store: SQLiteStore, run_id: str, result=None) -> str:
    run = store.get_run(run_id)
    results = result.results if result is not None else store.load_results(run_id)
    errors = sum(1 for r in results if r.error)
    cached = sum(1 for r in results if r.cached)
    lines = [
        f"Run {run.id}  {run.name or ''}".rstrip(),
        f"  target   {run.target_name} (version {run.target_version})",
        f"  dataset  {run.dataset_name}@{run.dataset_hash[:7]}  {len(results)}/{run.dataset_size} examples, "
        f"{errors} errors, {cached} from cache",
    ]
    if result is not None and result.resumed:
        lines.append(f"  resumed  {result.skipped} examples were already done")
    lines.append("")
    lines.append(f"  {'scorer':<20} {'mean':>7}   {'95% CI':<17} {'n':>5}")
    for name in run.scorers:
        values = [v for r in results if (v := r.score(name)) is not None]
        st = scorer_stats(values)
        if st["n"] == 0:
            lines.append(f"  {name:<20} {'-':>7}   {'-':<17} {0:>5}")
        else:
            ci = f"[{st['low']:.3f}, {st['high']:.3f}]"
            lines.append(f"  {name:<20} {st['mean']:>7.3f}   {ci:<17} {st['n']:>5}")
    return "\n".join(lines)
