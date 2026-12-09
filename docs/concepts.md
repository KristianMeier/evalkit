# Concepts and configuration

**Concepts**

- **Dataset**: JSONL with `id`, `input`, optional `expected` and `metadata`, versioned by a content hash.
- **Target**: what is tested. A Python function, an HTTP endpoint or a prompt + model.
- **Scorer**: `(input, output, expected) -> score in [0, 1] + reason`.
- **Run**: one target against one dataset with a set of scorers, stored in SQLite.
- **Experiment**: a group of runs that are compared.

**Runner**

- Async with a concurrency cap (`runner.concurrency`).
- Retries with exponential backoff and jitter (`max_retries`, `backoff_base`). Raise `NonRetryableError` to fail fast (HTTP 4xx does this).
- Cache on `(target version, input)`. A Python target's version is a hash of its function name and module file; a prompt target's is a hash of provider, model, system prompt, template and params. Errors are never cached. `--no-cache` turns it off.
- Each example is saved as soon as it finishes. `evalkit run eval.yaml --resume` continues the latest interrupted run with the same target and dataset; failed examples are retried.
- A target failure scores 0 (the system failed). A scorer failure (e.g. judge API down) is stored as "not scored" and left out of the average, not silently counted as 0.

**Statistics**

- Every mean gets a 95% percentile-bootstrap CI.
- `compare` pairs examples by id: difference of means with a bootstrap CI of the per-example differences, and a two-sided sign-flip permutation test (exact for up to 16 changed examples, Monte Carlo above that).
- **Regression rule:** a scorer regresses when the candidate is lower, p < `--alpha` (0.05) and the drop is larger than `--threshold` (0.02 on the 0–1 scale). Exit code 1 if any scorer regresses, 2 on usage errors.

**Config**

```yaml
name: tickets-baseline
experiment: ticket-classifier
dataset: tickets.jsonl
target:
  type: python                 # python | http | prompt
  function: classifier.py:classify
scorers:
  - type: exact
runner:
  concurrency: 4
  max_retries: 2
```

```yaml
target:                        # a prompt + model
  type: prompt
  provider: anthropic          # anthropic | openai-compat | fake
  model: claude-opus-5-5
  template: "Classify this support ticket: {{input}}"
---
target:                        # an HTTP endpoint (e.g. a running service)
  type: http
  url: http://localhost:8000/answer
  headers: {Authorization: "Bearer ${MY_API_KEY}"}
  body: {question: "{{input}}"}
  response_path: data.answer
```
