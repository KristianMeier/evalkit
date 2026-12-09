# Dashboard

`evalkit serve [--port 8765]` opens a local dashboard on the same SQLite file (FastAPI + HTMX, no build step, no account):

- **Runs**: every run with mean and 95% CI per scorer, filterable by experiment, target, status and name.
- **Run**: per-scorer summary, all examples with scores and latency, filter to imperfect or failed examples, sort by any scorer.
- **Example**: input, expected, output, every scorer's reason, each judge's reasoning.
- **Compare**: two runs side by side with the same paired statistics as `evalkit compare`, changed examples worst first, word-level diff of the outputs.
- **Target**: score per run over time with the CI as a band (click a point to open the run) and a table view.

![Compare view: a regression with the broken examples and output diffs](dashboard-compare.png)

Try it with demo data: `uv run python examples/seed_dashboard.py .evalkit/demo.db`, then `uv run evalkit --db .evalkit/demo.db serve`.

A third example, [examples/extraction](https://github.com/KristianMeier/evalkit/blob/main/examples/extraction), scores a JSON invoice extractor with a schema check plus two custom field scorers.
