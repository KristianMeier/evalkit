# evalkit

`evalkit` tests prompts, models and whole LLM systems against versioned datasets, puts a confidence interval on every number, and fails your CI only when a drop is statistically real.

![Scores over time for one target, with 95% confidence bands](dashboard-target.png)

> **Status:** all eight phases are built and tested (81+ tests, no real API calls in unit tests). Three sets of numbers are **not measured yet** because they need an `ANTHROPIC_API_KEY` (and, for calibration, 30+ of the owner's own ratings): the [real prompt case](https://github.com/KristianMeier/evalkit/blob/main/examples.md#3-support-prompt-on-claude-haiku-55-the-real-case), [judge calibration](https://github.com/KristianMeier/evalkit/blob/main/calibration.md) and [LLM-generated examples](https://github.com/KristianMeier/evalkit/blob/main/generate.md#growing-a-dataset). They are marked *pending* below, never filled with example numbers. The package is ready for PyPI as `evalkit-ci` but not published yet; see [Roadmap](https://github.com/KristianMeier/evalkit#roadmap).

## Quickstart

```bash
git clone https://github.com/KristianMeier/evalkit && cd evalkit       # or: pip install evalkit-ci (after the first release)
uv sync
uv run evalkit run examples/quickstart/eval.yaml --name baseline   # run, score, store in SQLite

## Where to go next

- [Concepts and configuration](https://github.com/KristianMeier/evalkit/blob/main/concepts.md)
- [Scorers](https://github.com/KristianMeier/evalkit/blob/main/scorers.md)
- [Statistics and the CI gate](https://github.com/KristianMeier/evalkit/blob/main/statistics.md)
- [Dashboard](https://github.com/KristianMeier/evalkit/blob/main/dashboard.md) · [Online eval](https://github.com/KristianMeier/evalkit/blob/main/online.md) · [Judge calibration](https://github.com/KristianMeier/evalkit/blob/main/calibration.md)
- [Generating data and red-teaming](https://github.com/KristianMeier/evalkit/blob/main/generate.md)
- [Examples](https://github.com/KristianMeier/evalkit/blob/main/examples.md) · [Python API](https://github.com/KristianMeier/evalkit/blob/main/python-api.md)
- [Comparison, what went wrong, limitations](https://github.com/KristianMeier/evalkit/blob/main/honesty.md)
