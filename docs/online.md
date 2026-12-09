# Online eval from production traces

`evalkit serve` also accepts OpenTelemetry traces at `POST /v1/traces` (OTLP/HTTP, JSON or protobuf, gzip ok), so any app instrumented with OpenTelemetry can point its exporter at it:

```bash
uv run evalkit serve --online examples/online/online.yaml       # sample rate, scorers, target dataset
OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://127.0.0.1:8765/v1/traces your-app
uv run python examples/online/support_bot.py                    # demo app using the real OTel SDK + exporter
```

- **Which spans:** anything with `gen_ai.*` attributes. It reads the current [GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai) (`gen_ai.input.messages`, `gen_ai.output.messages`, `gen_ai.system_instructions`, usage, model) and the older `gen_ai.prompt`/`gen_ai.completion` shapes (plain, as span events, or indexed as OpenLLMetry writes them). Spans without captured content are stored but cannot be scored; most instrumentations need an opt-in such as `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true`.
- **Sampling:** `sample_rate` of the traces are scored, decided by a hash of the trace id, so all spans of a trace get the same decision and a rerun agrees. Any trace can be scored on demand from its page.
- **Scorers** must be reference-free, because production has no expected answer: deterministic checks, `@scorer` functions, or an `llm_judge` with `reference: none` (a rubric that requires a reference is rejected at startup). `context_attribute: app.context` passes retrieved context from a span attribute to a RAG judge.
- **Dashboard → Online:** mean and 95% CI per scorer for the last 24 hours and 7 days, a daily chart, and filters to find low-scoring calls.
- **Add to dataset:** a button on each trace appends it to the JSONL dataset from the config, with an optional expected answer and the trace id, original output and online scores in `metadata`. A bad production answer becomes a regression test in one click. The target file is fixed by the config (the form cannot choose a path) and cross-site posts are refused.

![Online view: production calls scored with reference-free scorers](dashboard-online.png)

Measured on the demo bot (60 calls, 29 sampled and scored): it answered **0.517 [0.345, 0.690]** of questions; the rest were "I don't know". That is a real number from the run above, for a deliberately weak keyword bot, not a claim about any model.

Protobuf needs `pip install "evalkit-ci[otel]"` (JSON works without it).
