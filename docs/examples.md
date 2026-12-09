# Examples

Three complete examples, from no LLM at all to a prompt on a real model. All live in
[`examples/`](https://github.com/KristianMeier/evalkit/tree/main/examples).

## 1. Ticket classifier (no LLM, runs anywhere)

A keyword classifier for support tickets, 20 labelled tickets, exact-match scoring. This is the
quickstart and the target of the CI demo PR, where trimming the keyword lists was caught as a
regression: 0.900 [0.750, 1.000] → 0.550 [0.350, 0.750].

```bash
uv run evalkit run examples/quickstart/eval.yaml --name baseline
```

## 2. Invoice extraction (structured output, custom scorers)

A regex extractor turns invoice text into JSON. Three scorers show three kinds of check: the
output validates against a JSON schema, the share of fields that are right, and whether the total
is right within a cent.

```bash
uv run evalkit run examples/extraction/eval.yaml
```

Measured: json_schema 0.533 [0.267, 0.800], fields_correct 0.867 [0.800, 0.933],
total_correct 0.933 [0.800, 1.000] (n = 15). The schema failures are a missing vendor (`null`
where the schema wants a string), not wrong values, which is the point of scoring both.

## 3. Support prompt on Claude Haiku 5.5 (the real case)

Five versions of a support-assistant prompt, run against 40 questions with help-center facts,
scored by fact coverage, length and an LLM judge (reference-free, grading against the facts).
Version 5 is a "token-saving" rewrite that drops the facts: the regression the CI gate should catch.

```bash
uv sync --extra anthropic             # and put ANTHROPIC_API_KEY in .env
uv run python examples/support-prompt/run_case.py
```

Results are written to `examples/support-prompt/RESULTS.md`. **Status: not run yet** (no API key
was available when this was built); the README's case section says so until it has been run.

## More

- [`examples/online`](https://github.com/KristianMeier/evalkit/tree/main/examples/online): a demo app instrumented with the OpenTelemetry SDK, scored online.
- [`examples/calibration`](https://github.com/KristianMeier/evalkit/tree/main/examples/calibration): 40 answers to rate for judge calibration.
- [`examples/redteam`](https://github.com/KristianMeier/evalkit/tree/main/examples/redteam): two versions of a local toy bot to attack.
