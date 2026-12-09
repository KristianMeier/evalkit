# evalkit

`evalkit` tests prompts, models and whole LLM systems against versioned datasets and reports every score with a confidence interval, so you can tell a real improvement from noise.

> Status: phase 1 (core) done. See [Roadmap](#roadmap).

## Quickstart

```bash
git clone https://github.com/KristianMeier/evalkit && cd evalkit
uv sync
cd examples/quickstart
uv run evalkit run eval.yaml        # runs, scores, stores in .evalkit/evalkit.db
uv run evalkit run eval.yaml        # second run: served from cache
uv run evalkit list
```

## Concepts

- **Dataset**: JSONL with `id`, `input`, optional `expected` and `metadata`. Versioned by a content hash.
- **Target**: what is tested. A Python function, an HTTP endpoint or a prompt + model.
- **Scorer**: `(input, output, expected) -> score in [0, 1] + reason`.
- **Run**: one target against one dataset with a set of scorers, stored in SQLite.
- **Experiment**: a group of runs that are compared.

## Runner

- Async with a concurrency cap (`runner.concurrency`).
- Retries with exponential backoff and jitter (`max_retries`, `backoff_base`). Raise `NonRetryableError` to fail fast (HTTP 4xx does this).
- Cache on `(target version, input)`. A Python target's version is a hash of its module file; a prompt target's is a hash of provider, model, system prompt, template and params. Errors are never cached. `--no-cache` turns it off.
- Every example is saved as soon as it finishes. `evalkit run eval.yaml --resume` picks up the latest interrupted run with the same target and dataset; failed examples are retried.
- A target failure scores 0 (the system failed). A scorer failure (e.g. judge API down) is stored as "not scored" and left out of the average, rather than silently counted as 0.

## Python API

```python
from evalkit import evaluate
from evalkit.scorers import ExactMatch

result = evaluate(my_function, "data.jsonl", [ExactMatch()], name="baseline")
print(result.values("exact"))
```

## Roadmap

| Phase | Content | Status |
|---|---|---|
| 1 | Core: dataset, target, runner, cache, resume, CLI | done |
| 2 | Scorers: deterministic, embedding, LLM judge, pairwise, custom | |
| 3 | Statistics, `evalkit compare`, CI regression gate, GitHub Action | |
| 4 | Judge calibration against human ratings | |
| 5 | Dashboard | |
| 6 | Online eval from OpenTelemetry traces | |
| 7 | Synthetic data and red-teaming | |
| 8 | Real case study and PyPI release | |

## Development

```bash
uv sync
uv run pytest
```

Unit tests never call real LLM APIs.
