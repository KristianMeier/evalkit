import asyncio

import pytest
from fastapi.testclient import TestClient

from evalkit import Dataset, FunctionTarget, Runner, SQLiteStore
from evalkit.dashboard.app import create_app, word_diff
from evalkit.dashboard.charts import line_chart
from evalkit.scorers import Contains, ExactMatch


@pytest.fixture
def client(tmp_path):
    db = tmp_path / "d.db"
    store = SQLiteStore(db)
    ds = Dataset([{"id": f"e{i}", "input": f"question {i}", "expected": str(i)} for i in range(6)])
    for version, fn in (("v1", lambda x: x.split()[-1]), ("v2", lambda x: "0" if x.endswith(("3", "4")) else x.split()[-1])):
        asyncio.run(Runner(FunctionTarget(fn, name="qa", version=version), ds, [ExactMatch(), Contains(values=["1"], name="has_one")],
                           store).run(name=f"run-{version}", experiment="exp"))
    store.close()
    return TestClient(create_app(db))


def test_runs_page_and_filters(client):
    r = client.get("/")
    assert r.status_code == 200 and "run-v1" in r.text and "run-v2" in r.text and "[" in r.text
    r = client.get("/", params={"name": "run-v1"})
    assert "run-v1" in r.text and "run-v2</span>" not in r.text


def test_run_and_example_pages(client):
    r = client.get("/runs/run-v2", params={"show": "imperfect", "sort": "exact"})
    assert r.status_code == 200 and "e3" in r.text and "e1</a>" not in r.text  # e1 is perfect on both scorers
    r = client.get("/runs/run-v2/examples/e3")
    assert r.status_code == 200 and "expected 3" in r.text.replace("&#39;", "'").replace("'", "")
    assert client.get("/runs/run-v2/examples/nope").status_code == 404
    assert client.get("/runs/nope").status_code == 404


def test_compare_page(client):
    r = client.get("/compare", params={"a": "run-v1", "b": "run-v2"})
    assert r.status_code == 200
    assert "2 example(s)" in r.text and "<del>" in r.text and "<ins>" in r.text


def test_target_and_experiment_pages(client):
    r = client.get("/targets/qa")
    assert r.status_code == 200 and "<svg" in r.text and "polyline" in r.text and "Table view" in r.text
    assert "exp" in client.get("/experiments").text
    assert "qa" in client.get("/targets").text


def test_word_diff_escapes_html():
    a, b = word_diff("<b>old</b> text", "<b>new</b> text")
    assert "<del>" in a and "&lt;b&gt;" in a and "<ins>" in b


def test_line_chart_handles_gaps_and_single_points():
    svg = line_chart({"s": [{"mean": .5, "low": .4, "high": .6}, None, {"mean": .7, "low": .6, "high": .8}]}, ["a", "b", "c"])
    assert svg.count("<circle") >= 2 and "polygon" not in svg  # two isolated points, no band across the gap
