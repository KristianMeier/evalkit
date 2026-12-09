import gzip
import json

import pytest
from fastapi.testclient import TestClient

from evalkit.dashboard.app import create_app
from evalkit.llm import FakeLLM
from evalkit.online import extract_llm_calls, parse_otlp
from evalkit.online.evaluator import OnlineConfig, append_to_dataset, sampled
from evalkit.scorers import Regex
from evalkit.scorers.llm_judge import Judge, LLMJudge


def kv(key, value):
    if isinstance(value, bool):
        v = {"boolValue": value}
    elif isinstance(value, int):
        v = {"intValue": str(value)}
    else:
        v = {"stringValue": value}
    return {"key": key, "value": v}


def otlp(*spans, service="support-bot"):
    return {"resourceSpans": [{"resource": {"attributes": [kv("service.name", service)]},
                               "scopeSpans": [{"scope": {"name": "test"}, "spans": list(spans)}]}]}


def chat_span(trace_id, span_id, question, answer, **extra):
    attrs = [
        kv("gen_ai.operation.name", "chat"),
        kv("gen_ai.request.model", "demo-model"),
        kv("gen_ai.input.messages", json.dumps([{"role": "user", "parts": [{"type": "text", "content": question}]}])),
        kv("gen_ai.output.messages", json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": answer}],
                                                  "finish_reason": "stop"}])),
        kv("gen_ai.usage.input_tokens", 12),
    ] + [kv(k, v) for k, v in extra.items()]
    return {"traceId": trace_id, "spanId": span_id, "name": "chat demo-model",
            "startTimeUnixNano": "1765300000000000000", "endTimeUnixNano": "1765300000250000000", "attributes": attrs}


# ---- parsing --------------------------------------------------------------------------------


def test_parse_current_genai_conventions():
    body = json.dumps(otlp(chat_span("aa" * 16, "bb" * 8, "How do I reset my password?", "Use the reset link."))).encode()
    [call] = extract_llm_calls(parse_otlp(body))
    assert call.service == "support-bot" and call.model == "demo-model" and call.operation == "chat"
    assert call.user_text == "How do I reset my password?" and call.output == "Use the reset link."
    assert call.usage == {"input_tokens": 12} and call.duration_ms == 250
    assert call.eval_input() == "How do I reset my password?"


def test_parse_legacy_shapes_and_skip_non_llm_spans():
    legacy = {"traceId": "01" * 16, "spanId": "02" * 8, "name": "llm", "attributes": [
        kv("gen_ai.system", "openai"), kv("gen_ai.prompt.0.role", "system"), kv("gen_ai.prompt.0.content", "Be brief."),
        kv("gen_ai.prompt.1.role", "user"), kv("gen_ai.prompt.1.content", "Hi"), kv("gen_ai.completion.0.content", "Hello")]}
    events = {"traceId": "03" * 16, "spanId": "04" * 8, "name": "llm", "attributes": [kv("gen_ai.request.model", "m")],
              "events": [{"name": "gen_ai.content.prompt", "attributes": [kv("gen_ai.prompt", "Q?")]},
                         {"name": "gen_ai.content.completion", "attributes": [kv("gen_ai.completion", "A.")]}]}
    http = {"traceId": "05" * 16, "spanId": "06" * 8, "name": "GET /", "attributes": [kv("http.method", "GET")]}
    calls = extract_llm_calls(parse_otlp(json.dumps(otlp(legacy, events, http)).encode()))
    assert len(calls) == 2
    assert calls[0].system == "Be brief." and calls[0].user_text == "Hi" and calls[0].output == "Hello"
    assert calls[1].user_text == "Q?" and calls[1].output == "A."


def test_gzip_and_context_attribute():
    span = chat_span("ab" * 16, "cd" * 8, "What is the refund window?", "30 days.", **{"app.context": "Refunds: 30 days."})
    body = gzip.compress(json.dumps(otlp(span)).encode())
    [call] = extract_llm_calls(parse_otlp(body, "application/json", "gzip"))
    assert call.eval_input("app.context") == {"question": "What is the refund window?", "context": "Refunds: 30 days."}


def test_protobuf_export_from_the_real_sdk():
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    mem = InMemorySpanExporter()
    provider = TracerProvider(resource=Resource.create({"service.name": "pb-bot"}))
    provider.add_span_processor(SimpleSpanProcessor(mem))
    with provider.get_tracer("t").start_as_current_span("chat m") as span:
        span.set_attribute("gen_ai.operation.name", "chat")
        span.set_attribute("gen_ai.request.model", "m")
        span.set_attribute("gen_ai.input.messages", json.dumps([{"role": "user", "parts": [{"type": "text", "content": "ping"}]}]))
        span.set_attribute("gen_ai.output.messages", json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": "pong"}]}]))
    body = encode_spans(mem.get_finished_spans()).SerializeToString()
    [call] = extract_llm_calls(parse_otlp(body, "application/x-protobuf"))
    assert call.service == "pb-bot" and call.user_text == "ping" and call.output == "pong" and len(call.trace_id) == 32


# ---- sampling and config ----------------------------------------------------------------------


def test_sampling_is_deterministic_and_close_to_rate():
    ids = [f"{i:032x}" for i in range(4000)]
    picked = [t for t in ids if sampled(t, 0.25)]
    assert 0.22 < len(picked) / len(ids) < 0.28
    assert picked == [t for t in ids if sampled(t, 0.25)]
    assert all(sampled(t, 1) for t in ids[:10]) and not any(sampled(t, 0) for t in ids[:10])


def test_online_config_rejects_reference_required_judge(tmp_path):
    with pytest.raises(ValueError, match="reference"):
        OnlineConfig.from_dict({"scorers": [{"type": "llm_judge", "rubric": {"name": "c", "criteria": "x", "reference": "required"},
                                             "judges": [{"provider": "fake", "model": "f"}]}]}, tmp_path)


def test_append_to_dataset_refuses_duplicates(tmp_path):
    p = tmp_path / "d.jsonl"
    append_to_dataset(p, {"id": "a", "input": "x"})
    append_to_dataset(p, {"id": "b", "input": "y"})
    with pytest.raises(ValueError):
        append_to_dataset(p, {"id": "a", "input": "z"})
    assert [json.loads(line)["id"] for line in p.read_text().splitlines()] == ["a", "b"]


# ---- receiver + pages ---------------------------------------------------------------------------


@pytest.fixture
def online(tmp_path):
    judge_llm = FakeLLM(lambda messages, model, system: json.dumps(
        {"reasoning": "refuses" if "I don't know" in messages[0]["content"] else "answers", "score":
         1 if "I don't know" in messages[0]["content"] else 5}))
    rubric = {"name": "helpful", "criteria": "Does the response answer the question?", "scale": [1, 5], "reference": "none"}
    cfg = OnlineConfig(sample_rate=1.0, dataset=tmp_path / "from_prod.jsonl",
                       scorers=[LLMJudge(rubric, [Judge(judge_llm, "fake-judge")]),
                                Regex(r"(?i)as an ai", negate=True, name="no_ai_disclaimer")])
    client = TestClient(create_app(tmp_path / "o.db", online=cfg))
    return client, cfg, judge_llm


def test_receive_score_and_add_to_dataset(online):
    client, cfg, judge_llm = online
    body = otlp(chat_span("11" * 16, "21" * 8, "How do I export data?", "Settings > Export."),
                chat_span("12" * 16, "22" * 8, "Can I pay by invoice?", "I don't know."))
    r = client.post("/v1/traces", json=body)
    assert r.status_code == 200 and r.json() == {}
    assert len(judge_llm.calls) == 2  # background scoring ran
    assert "# Reference answer" not in judge_llm.calls[0]["messages"][0]["content"]
    client.post("/v1/traces", json=body)  # duplicate export is ignored
    page = client.get("/traces").text
    assert page.count('href="/traces/') == 2 and "helpful" in page and "Last 24 h" in page
    low = client.get("/traces", params={"below": "1"}).text
    assert "Can I pay by invoice?" in low and "How do I export data?" not in low

    detail = client.get("/traces/2").text
    assert "I don&#39;t know." in detail and "refuses" in detail and "Add to dataset" in detail
    r = client.post("/traces/2/add", data={"example_id": "invoice-payment", "expected": "Yes, on the Business plan."})
    assert r.status_code == 200 and "Added" in r.text
    ex = json.loads(cfg.dataset.read_text().splitlines()[0])
    assert ex["input"] == "Can I pay by invoice?" and ex["expected"] == "Yes, on the Business plan."
    assert ex["metadata"]["source"] == "online-trace" and ex["metadata"]["online_scores"]["helpful"] == 0.0
    assert client.post("/traces/2/add", data={"example_id": "invoice-payment"}).status_code == 409
    assert client.post("/traces/1/add", data={"example_id": "x"}, headers={"origin": "https://evil.example"}).status_code == 403


def test_receiver_rejects_garbage_and_keeps_contentless_spans(online):
    client, _, judge_llm = online
    assert client.post("/v1/traces", content=b"not json", headers={"content-type": "application/json"}).status_code == 400
    span = {"traceId": "77" * 16, "spanId": "88" * 8, "name": "chat m", "attributes": [kv("gen_ai.operation.name", "chat")]}
    client.post("/v1/traces", json=otlp(span))
    assert not judge_llm.calls
    assert "no content" in client.get("/traces").text


def test_scorer_failure_is_recorded_not_lost(tmp_path):
    def boom(**_):
        raise RuntimeError("judge API down")
    cfg = OnlineConfig(sample_rate=1.0, scorers=[LLMJudge({"name": "h", "criteria": "x", "reference": "none"},
                                                          [Judge(FakeLLM(boom), "f")])])
    client = TestClient(create_app(tmp_path / "o.db", online=cfg))
    client.post("/v1/traces", json=otlp(chat_span("31" * 16, "41" * 8, "q", "a")))
    page = client.get("/traces/1").text
    assert "error" in page and "judge API down" in page
