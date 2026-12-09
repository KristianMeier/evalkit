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

## Scorers

| YAML `type` | Class | Score |
|---|---|---|
| `exact` | `ExactMatch` | 1 if output equals expected (case/whitespace-insensitive by default; expected may be a list) |
| `contains` | `Contains` | share of required substrings found (`mode: any` for at-least-one) |
| `numeric` | `NumericTolerance` | 1 if the last number in the output is within `abs_tol` / `rel_tol` |
| `regex` | `Regex` | 1 if the pattern matches (`negate: true` for "must not match") |
| `json_schema` | `JSONSchema` | 1 if the output is JSON (fences tolerated) that validates |
| `similarity` | `EmbeddingSimilarity` | cosine similarity to expected; offline hashing embedder by default, any OpenAI-compatible `/embeddings` endpoint optionally |
| `llm_judge` | `LLMJudge` | rubric from YAML, structured output `{reasoning, score}`, normalized to [0, 1]; several judges with majority vote |
| `pairwise` | `PairwiseScorer` | judge picks the better of output vs. reference; asked in both orders, and a disagreement counts as a tie (removes position bias) |
| `custom` | `@scorer` | any Python function |

```python
from evalkit.scorers import scorer

@scorer
def short_enough(output):
    return len(output) < 280
```

A rubric (see [examples/rubrics/correctness.yaml](examples/rubrics/correctness.yaml)):

```yaml
name: correctness
criteria: Does the response answer the question correctly and completely?
scale: [1, 5]           # or "binary"
reference: optional     # required | optional | none
```

```yaml
scorers:
  - type: llm_judge
    rubric: rubrics/correctness.yaml
    judges:
      - {provider: anthropic, model: claude-opus-5-5}
      - {provider: openai-compat, model: my-model, client: {base_url: "http://localhost:8080/v1"}}
```

LLM providers: `anthropic` (official SDK, `pip install evalkit[anthropic]`), `openai-compat` (any chat-completions endpoint, e.g. a local gateway) and `fake` (for tests).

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
| 2 | Scorers: deterministic, embedding, LLM judge, pairwise, custom | done |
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
