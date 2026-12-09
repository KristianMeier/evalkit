import asyncio
import json
import shutil
from pathlib import Path

import httpx
import pytest

from evalkit import Dataset, FunctionTarget, HTTPTarget, NonRetryableError, PromptTarget, SQLiteStore
from evalkit.cli import main
from evalkit.core.target import extract_path, render_template
from evalkit.llm import FakeLLM

ROOT = Path(__file__).resolve().parents[1]


def test_dataset_roundtrip_and_hash(tmp_path):
    ds = Dataset([{"id": "1", "input": "a", "expected": "b"}, {"id": "2", "input": {"q": 1}, "metadata": {"k": "v"}}])
    p = tmp_path / "d.jsonl"
    ds.to_jsonl(p)
    ds2 = Dataset.from_jsonl(p)
    assert ds2.hash == ds.hash
    assert Dataset(list(reversed(ds.examples))).hash == ds.hash  # order independent
    changed = Dataset([{"id": "1", "input": "a", "expected": "c"}, ds.examples[1]])
    assert changed.hash != ds.hash


def test_dataset_rejects_duplicates_and_bad_lines(tmp_path):
    with pytest.raises(ValueError):
        Dataset([{"id": "1", "input": "a"}, {"id": "1", "input": "b"}])
    p = tmp_path / "bad.jsonl"
    p.write_text('{"id": "1", "input": "a"}\n{"input": "missing id"}\n')
    with pytest.raises(ValueError, match="bad.jsonl:2"):
        Dataset.from_jsonl(p)


def test_render_template():
    assert render_template("Q: {{input}}", "hi") == "Q: hi"
    assert render_template("{{input.q}} / {{ input.n }}", {"q": "x", "n": 3}) == "x / 3"
    assert render_template({"messages": [{"content": "{{input}}"}]}, "hi") == {"messages": [{"content": "hi"}]}
    assert render_template("{{input}}", {"raw": 1}) == {"raw": 1}
    assert extract_path({"choices": [{"message": {"content": "ok"}}]}, "choices.0.message.content") == "ok"


def test_function_target_version_tracks_module(tmp_path):
    def f(x):
        return x

    def g(x):
        return x

    t = FunctionTarget(f)
    assert t.version == FunctionTarget(f).version
    assert FunctionTarget(f, version="pinned").version == "pinned"
    # Two functions in the same file with the same display name must not share a cache entry
    assert FunctionTarget(f, name="same").version != FunctionTarget(g, name="same").version


def test_http_target():
    def handler(request: httpx.Request):
        body = json.loads(request.content)
        if body["input"] == "bad":
            return httpx.Response(400, text="bad input")
        assert request.headers["authorization"] == "Bearer secret"
        return httpx.Response(200, json={"data": {"answer": body["input"].upper()}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    import os
    os.environ["EVALKIT_TEST_TOKEN"] = "secret"
    t = HTTPTarget("http://test/api", headers={"authorization": "Bearer ${EVALKIT_TEST_TOKEN}"}, response_path="data.answer", client=client)
    assert asyncio.run(t("hi")) == "HI"
    with pytest.raises(NonRetryableError):
        asyncio.run(t("bad"))
    # credentials are not part of the version
    t2 = HTTPTarget("http://test/api", headers={"authorization": "other"}, response_path="data.answer")
    assert t.version == t2.version


def test_prompt_target_uses_client():
    llm = FakeLLM(["positive"])
    t = PromptTarget("Classify: {{input}}", llm, "some-model", system="Be brief", params={"temperature": 0})
    assert asyncio.run(t("great!")) == "positive"
    assert llm.calls[0]["messages"][0]["content"] == "Classify: great!"
    assert llm.calls[0]["system"] == "Be brief"
    assert t.version != PromptTarget("Label: {{input}}", llm, "some-model").version


def test_store_resolve_run(tmp_path):
    s = SQLiteStore(tmp_path / "s.db")
    common = dict(experiment=None, target_name="t", target_version="v", dataset_name="d", dataset_hash="h", dataset_size=1, scorers=[], config={})
    a = s.create_run(name="nightly", **common)
    b = s.create_run(name="nightly", **common)
    assert s.resolve_run(a).id == a
    assert s.resolve_run(a[:6]).id == a
    assert s.resolve_run("nightly").id == b
    assert s.resolve_run("latest").id == b
    with pytest.raises(KeyError):
        s.resolve_run("nope")


def test_cli_quickstart_end_to_end(tmp_path, capsys):
    shutil.copytree(ROOT / "examples" / "quickstart", tmp_path / "qs")
    db = str(tmp_path / "e.db")
    assert main(["--db", db, "run", str(tmp_path / "qs" / "eval.yaml")]) == 0
    out = capsys.readouterr().out
    assert "exact" in out and "95% CI" in out and "20/20 examples" in out
    assert main(["--db", db, "list"]) == 0
    assert "tickets-baseline" in capsys.readouterr().out
    assert main(["--db", db, "show", "latest"]) == 0
