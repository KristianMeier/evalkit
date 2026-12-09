import asyncio
import json
import math
import random

import pytest
from fastapi.testclient import TestClient

from evalkit.calibration.agreement import agreement_report, cohen_kappa, kappa_difference
from evalkit.calibration.report import build_report, format_report
from evalkit.calibration.store import CalibrationStore, to_raw
from evalkit.dashboard.app import create_app
from evalkit.llm import FakeLLM
from evalkit.scorers.llm_judge import Judge, LLMJudge, Rubric
from evalkit.store.sqlite import SQLiteStore

RUBRIC = {"name": "quality", "criteria": "Is the answer correct and specific?", "scale": [1, 5], "reference": "none",
          "levels": {1: "wrong", 3: "partly", 5: "perfect"}}


# ---- statistics -----------------------------------------------------------------------------


def test_kappa_textbook_example():
    # Wikipedia's example: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no -> kappa = 0.4
    a = [1] * 25 + [0] * 25
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert cohen_kappa(a, b, [0, 1]) == pytest.approx(0.4)


def test_kappa_edge_cases_and_weighting():
    cats = [1, 2, 3, 4, 5]
    x = [1, 2, 3, 4, 5, 3, 2]
    assert cohen_kappa(x, x, cats, "quadratic") == pytest.approx(1)
    assert math.isnan(cohen_kappa([3, 3, 3], [3, 3, 3], cats))  # no variation: kappa undefined
    near = [min(5, v + 1) for v in x]  # always off by one
    assert cohen_kappa(x, near, cats, "quadratic") > 0.5 > cohen_kappa(x, near, cats, None)
    rng = random.Random(0)
    h = [rng.randint(1, 5) for _ in range(2000)]
    j = [rng.randint(1, 5) for _ in range(2000)]
    assert abs(cohen_kappa(h, j, cats, "quadratic")) < 0.06  # independent raters: ~0


def test_agreement_report_has_cis_and_bias():
    h = [1, 2, 3, 4, 5] * 8
    j = [min(5, v + 1) for v in h]  # lenient judge
    r = agreement_report(h, j, [1, 2, 3, 4, 5], n_resamples=500)
    assert r["n"] == 40 and r["bias"]["value"] == pytest.approx(0.8)
    assert r["kappa"]["low"] <= r["kappa"]["value"] <= r["kappa"]["high"]
    assert r["within_one"] == 1.0 and sum(map(sum, r["confusion"])) == 40


def test_kappa_difference_detects_a_better_judge():
    rng = random.Random(1)
    h = [rng.randint(1, 5) for _ in range(60)]
    bad = [rng.randint(1, 5) for _ in h]
    good = [v if rng.random() < .85 else rng.randint(1, 5) for v in h]
    d = kappa_difference(h, bad, good, [1, 2, 3, 4, 5], n_resamples=500)
    assert d["value"] > 0 and d["low"] > 0


def test_to_raw_rounds_ties_up_and_handles_binary():
    r = Rubric.from_dict(RUBRIC)
    assert to_raw(r, 0.0) == 1 and to_raw(r, 1.0) == 5 and to_raw(r, 0.625) == 4  # median of 3 and 4 -> 3.5 -> 4
    assert to_raw(Rubric.from_dict({**RUBRIC, "scale": "binary"}), 1.0) == 1.0


# ---- end to end -----------------------------------------------------------------------------


def judge_that_reads_hint(bias=0):
    """Fake judge: the item output starts with the 'true' score; it adds `bias`."""
    def reply(messages, model, system):
        text = messages[0]["content"]
        true = int(text.split("<response>\n", 1)[1][0])
        return json.dumps({"reasoning": f"looks like a {true}", "score": max(1, min(5, true + bias))})
    return FakeLLM(reply)


@pytest.fixture
def setup(tmp_path):
    db = tmp_path / "c.db"
    store = SQLiteStore(db)
    items = [{"id": f"i{n:02d}", "input": {"question": f"q{n}", "context": "facts"}, "output": f"{1 + n % 5} answer {n}"}
             for n in range(32)]
    cs = CalibrationStore(store)
    cs.create_set("demo", Rubric.from_dict(RUBRIC), items)
    return db, store, cs


def test_rating_page_is_blind_and_saves_ratings(setup):
    db, store, cs = setup
    asyncio.run(cs.run_judge("demo", LLMJudge(RUBRIC, [Judge(judge_that_reads_hint(), "fake")])))
    client = TestClient(create_app(db))
    page = client.get("/calibration/demo/rate").text
    assert "i00" in page and "looks like" not in page  # the judge's reasoning is never shown while rating
    for it in cs.items("demo"):
        r = client.post(f"/calibration/demo/rate/{it['id']}", data={"raw": it["output"][0], "note": ""}, follow_redirects=False)
        assert r.status_code == 303
    assert "All 32 items rated" in client.get("/calibration/demo/rate").text
    assert client.post("/calibration/demo/rate/i00", data={"raw": "9"}).status_code == 400  # off the scale
    assert client.post("/calibration/demo/rate/i00", data={"raw": "3"}, headers={"origin": "https://evil.example"}).status_code == 403
    report = client.get("/calibration/demo").text
    assert "Quadratic-weighted kappa" in report and "1.00" in report and "Only" not in report


def test_report_versions_and_disagreements(setup):
    db, store, cs = setup
    for it in cs.items("demo"):
        cs.rate("demo", it["id"], float(it["output"][0]))
    asyncio.run(cs.run_judge("demo", LLMJudge(RUBRIC, [Judge(judge_that_reads_hint(bias=1), "fake")])))  # v1: lenient
    stricter = {**RUBRIC, "criteria": RUBRIC["criteria"] + " Be strict."}
    asyncio.run(cs.run_judge("demo", LLMJudge(stricter, [Judge(judge_that_reads_hint(bias=0), "fake")])))  # v2: calibrated
    rep = build_report(cs, "demo")
    assert [c["version"] for c in rep["configs"]] == [1, 2]
    v1, v2 = rep["configs"]
    assert v1["report"]["bias"]["value"] > 0.5 and v1["disagreements"] and v1["disagreements"][0]["reasoning"]
    assert v2["report"]["kappa"]["value"] == pytest.approx(1) and not v2["disagreements"]
    [change] = rep["changes"]
    assert change["from"] == 1 and change["to"] == 2 and change["value"] > 0
    text = format_report(rep)
    assert "v1 -> v2" in text and "bias" in text


def test_report_warns_below_30_ratings_and_judge_errors(setup):
    db, store, cs = setup
    for it in cs.items("demo")[:10]:
        cs.rate("demo", it["id"], 3)

    def boom(**_):
        raise RuntimeError("rate limited")
    asyncio.run(cs.run_judge("demo", LLMJudge(RUBRIC, [Judge(FakeLLM(boom), "fake")])))
    text = format_report(build_report(cs, "demo"))
    assert "Only 10 human ratings" in text and "judge errors" in text


def test_cli_import_and_report(tmp_path, capsys):
    from evalkit.cli import main
    items = tmp_path / "items.jsonl"
    items.write_text("\n".join(json.dumps({"id": f"x{i}", "input": "q", "output": "a"}) for i in range(3)), encoding="utf-8")
    rubric = tmp_path / "r.yaml"
    rubric.write_text("name: q\ncriteria: ok?\nscale: binary\nreference: none\n", encoding="utf-8")
    db = str(tmp_path / "c.db")
    assert main(["--db", db, "judge-calibrate", "import", "s", "--items", str(items), "--rubric", str(rubric)]) == 0
    assert main(["--db", db, "judge-calibrate", "report", "s"]) == 0
    out = capsys.readouterr().out
    assert "3 items" in out and "No judge results yet" in out
    with pytest.raises(ValueError):
        main(["--db", db, "judge-calibrate", "import", "s", "--items", str(items), "--rubric", str(rubric)])
