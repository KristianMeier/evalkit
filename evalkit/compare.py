"""`evalkit compare run_a run_b`: per-scorer difference with CI and p-value, changed examples, regression gate."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from evalkit.stats.significance import PairedResult, paired_comparison
from evalkit.store.sqlite import ResultRecord, RunRecord, SQLiteStore


@dataclass
class ExampleChange:
    example_id: str
    score_a: float
    score_b: float
    input: Any
    expected: Any
    output_a: Any
    output_b: Any
    reason_b: str

    @property
    def delta(self) -> float:
        return self.score_b - self.score_a


@dataclass
class ScorerComparison:
    scorer: str
    stats: PairedResult
    regression: bool
    improvement: bool
    worse: list[ExampleChange] = field(default_factory=list)
    better: list[ExampleChange] = field(default_factory=list)


@dataclass
class Comparison:
    run_a: RunRecord
    run_b: RunRecord
    scorers: list[ScorerComparison]
    threshold: float
    alpha: float
    warnings: list[str]

    @property
    def regressed(self) -> list[str]:
        return [s.scorer for s in self.scorers if s.regression]


def compare_runs(store: SQLiteStore, ref_a: str, ref_b: str, *, threshold: float = 0.02, alpha: float = 0.05,
                 scorers: list[str] | None = None) -> Comparison:
    """Run A is the baseline, run B the candidate. Differences are B - A.

    A scorer is a regression when B is lower, the paired test is significant (p < alpha)
    and the drop is larger than `threshold` (in score units, i.e. 0.02 = 2 points on a 0-1 scale).
    """
    run_a, run_b = store.resolve_run(ref_a), store.resolve_run(ref_b)
    res_a = {r.example_id: r for r in store.load_results(run_a.id)}
    res_b = {r.example_id: r for r in store.load_results(run_b.id)}
    warnings = []
    if run_a.dataset_hash != run_b.dataset_hash:
        warnings.append(f"Datasets differ ({run_a.dataset_name}@{run_a.dataset_hash[:7]} vs {run_b.dataset_name}@{run_b.dataset_hash[:7]}); "
                        "comparing the examples both runs share.")
    shared = set(res_a) & set(res_b)
    if len(shared) < max(len(res_a), len(res_b)):
        warnings.append(f"{len(shared)} shared examples (A has {len(res_a)}, B has {len(res_b)}).")
    names = [s for s in run_a.scorers if s in run_b.scorers]
    if scorers:
        names = [s for s in names if s in scorers]
    missing = set(run_a.scorers) ^ set(run_b.scorers)
    if missing:
        warnings.append(f"Scorers only in one run are skipped: {sorted(missing)}")

    out = []
    for name in names:
        a = {i: v for i, r in res_a.items() if (v := r.score(name)) is not None}
        b = {i: v for i, r in res_b.items() if (v := r.score(name)) is not None}
        st = paired_comparison(a, b)
        significant = st.p_value < alpha
        sc = ScorerComparison(
            scorer=name, stats=st,
            regression=significant and st.diff < 0 and -st.diff > threshold,
            improvement=significant and st.diff > 0 and st.diff > threshold,
        )
        for i in sorted(set(a) & set(b)):
            if a[i] == b[i]:
                continue
            ra, rb = res_a[i], res_b[i]
            ch = ExampleChange(i, a[i], b[i], rb.input, rb.expected, ra.output, rb.output, rb.scores[name][1])
            (sc.worse if ch.delta < 0 else sc.better).append(ch)
        sc.worse.sort(key=lambda c: c.delta)
        sc.better.sort(key=lambda c: -c.delta)
        out.append(sc)
    return Comparison(run_a, run_b, out, threshold, alpha, warnings)


# ---- formatting -------------------------------------------------------------------

def _verdict(s: ScorerComparison) -> str:
    if s.regression:
        return "REGRESSION"
    if s.improvement:
        return "improved"
    if s.stats.p_value < 0.05 and s.stats.diff != 0:
        return "changed (within threshold)"
    return "no significant change"


def _short(v: Any, n: int = 90) -> str:
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 3] + "..."


def format_text(c: Comparison, max_examples: int = 10) -> str:
    lines = [f"A (baseline)  {c.run_a.id}  {c.run_a.name or ''}  target {c.run_a.target_version}",
             f"B (candidate) {c.run_b.id}  {c.run_b.name or ''}  target {c.run_b.target_version}"]
    lines += [f"! {w}" for w in c.warnings]
    lines.append("")
    lines.append(f"{'scorer':<18} {'A':>7} {'B':>7} {'B-A':>8}  {'95% CI of B-A':<18} {'p':>7}  verdict")
    for s in c.scorers:
        st = s.stats
        lines.append(f"{s.scorer:<18} {st.mean_a:>7.3f} {st.mean_b:>7.3f} {st.diff:>+8.3f}  "
                     f"[{st.low:+.3f}, {st.high:+.3f}]  {st.p_value:>7.4f}  {_verdict(s)}  (n={st.n})")
    for s in c.scorers:
        if s.worse:
            lines.append(f"\nWorse on {s.scorer} ({len(s.worse)}):")
            for ch in s.worse[:max_examples]:
                lines.append(f"  {ch.example_id}: {ch.score_a:.2f} -> {ch.score_b:.2f}  {_short(ch.input, 60)}  | A: {_short(ch.output_a, 30)}  B: {_short(ch.output_b, 30)}")
        if s.better:
            lines.append(f"\nBetter on {s.scorer} ({len(s.better)}):")
            for ch in s.better[:max_examples]:
                lines.append(f"  {ch.example_id}: {ch.score_a:.2f} -> {ch.score_b:.2f}  {_short(ch.input, 60)}")
    lines.append("")
    lines.append(f"Regression rule: B lower, p < {c.alpha} and drop > {c.threshold}.  "
                 + (f"FAILED: {', '.join(c.regressed)}" if c.regressed else "PASSED"))
    return "\n".join(lines)


def _md(v: Any, n: int = 120) -> str:
    return _short(v, n).replace("|", "\\|").replace("`", "'")


def format_markdown(c: Comparison, max_examples: int = 15) -> str:
    head = "### :x: evalkit: regression detected" if c.regressed else "### :white_check_mark: evalkit: no significant regression"
    lines = [head, "",
             f"Baseline `{c.run_a.name or c.run_a.id}` (target `{c.run_a.target_version}`) vs candidate `{c.run_b.name or c.run_b.id}` "
             f"(target `{c.run_b.target_version}`), dataset `{c.run_b.dataset_name}@{c.run_b.dataset_hash[:7]}`.", ""]
    lines += [f"> :warning: {w}" for w in c.warnings]
    lines += ["| Scorer | Baseline [95% CI] | Candidate [95% CI] | Difference [95% CI] | p | Verdict |",
              "|---|---|---|---|---|---|"]
    for s in c.scorers:
        st = s.stats
        verdict = _verdict(s)
        verdict = f"**{verdict}**" if s.regression else verdict
        lines.append(f"| {s.scorer} | {st.mean_a:.3f} [{st.ci_a[0]:.3f}, {st.ci_a[1]:.3f}] | {st.mean_b:.3f} [{st.ci_b[0]:.3f}, {st.ci_b[1]:.3f}] "
                     f"| {st.diff:+.3f} [{st.low:+.3f}, {st.high:+.3f}] | {st.p_value:.4f} | {verdict} |")
    for s in c.scorers:
        if s.worse:
            lines += ["", f"<details open><summary><b>{len(s.worse)} example(s) got worse on {s.scorer}</b></summary>", "",
                      "| Example | Input | Expected | Baseline output | Candidate output | Score |", "|---|---|---|---|---|---|"]
            for ch in s.worse[:max_examples]:
                lines.append(f"| `{ch.example_id}` | {_md(ch.input)} | {_md(ch.expected, 40)} | {_md(ch.output_a, 60)} | {_md(ch.output_b, 60)} | {ch.score_a:.2f} → {ch.score_b:.2f} |")
            if len(s.worse) > max_examples:
                lines.append(f"\n…and {len(s.worse) - max_examples} more.")
            lines.append("\n</details>")
        if s.better:
            lines += ["", f"<details><summary>{len(s.better)} example(s) got better on {s.scorer}</summary>", ""]
            lines += [f"- `{ch.example_id}` {ch.score_a:.2f} → {ch.score_b:.2f}: {_md(ch.input)}" for ch in s.better[:max_examples]]
            lines.append("\n</details>")
    lines += ["", f"<sub>Paired sign-flip test per example; bootstrap 95% CIs. Fails when a scorer drops with p < {c.alpha} "
                  f"and by more than {c.threshold}.</sub>"]
    return "\n".join(lines)


def to_json(c: Comparison) -> str:
    return json.dumps({
        "run_a": c.run_a.id, "run_b": c.run_b.id, "threshold": c.threshold, "alpha": c.alpha, "warnings": c.warnings,
        "regressed": c.regressed,
        "scorers": [{"scorer": s.scorer, **asdict(s.stats), "regression": s.regression, "improvement": s.improvement,
                     "worse": [ch.example_id for ch in s.worse], "better": [ch.example_id for ch in s.better]} for s in c.scorers],
    }, indent=2, default=str)


# ---- CLI --------------------------------------------------------------------------

def cmd_compare(args) -> int:
    store = SQLiteStore(args.db)
    try:
        c = compare_runs(store, args.run_a, args.run_b, threshold=args.threshold, alpha=args.alpha,
                         scorers=args.scorer or None)
    except KeyError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    text = {"text": format_text, "markdown": format_markdown, "json": to_json}[args.format](c)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 1 if c.regressed else 0


def add_compare_parser(sub) -> None:
    p = sub.add_parser("compare", help="Compare two runs (A = baseline, B = candidate); exit 1 on a significant regression")
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.add_argument("--threshold", type=float, default=0.02, help="Minimum drop (0-1 scale) that counts as a regression")
    p.add_argument("--alpha", type=float, default=0.05, help="Significance level")
    p.add_argument("--scorer", action="append", help="Only gate on these scorers (repeatable)")
    p.add_argument("--format", choices=["text", "markdown", "json"], default="text")
    p.add_argument("-o", "--output", help="Write the report to a file")
    p.set_defaults(fn=cmd_compare)
