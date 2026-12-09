import asyncio
import json
from pathlib import Path

import pytest

from evalkit.core.dataset import Example
from evalkit.llm import FakeLLM
from evalkit.scorers import (
    Contains, EmbeddingSimilarity, ExactMatch, JSONSchema, Judge, LLMJudge, NumericTolerance,
    PairwiseJudge, PairwiseScorer, Regex, Rubric, Score, build_scorer, scorer,
)

ROOT = Path(__file__).resolve().parents[1]


def s(sc, input=None, output=None, expected=None) -> Score:
    return asyncio.run(sc.ascore(input, output, expected))


# ---- deterministic -------------------------------------------------------------

def test_exact_match():
    assert s(ExactMatch(), output="  Billing ", expected="billing").value == 1.0
    assert s(ExactMatch(case_sensitive=True), output="Billing", expected="billing").value == 0.0
    assert s(ExactMatch(), output="b", expected=["a", "b"]).value == 1.0
    assert s(ExactMatch(), output="x", expected=None).value is None


def test_contains():
    assert s(Contains(), output="Paris is the capital of France", expected=["paris", "france"]).value == 1.0
    assert s(Contains(), output="Paris", expected=["paris", "france"]).value == 0.5
    assert s(Contains(mode="any"), output="Paris", expected=["paris", "france"]).value == 1.0
    assert s(Contains(values=["sorry"]), output="All good").value == 0.0


def test_numeric_tolerance():
    assert s(NumericTolerance(), output="The answer is 42.", expected=42).value == 1.0
    assert s(NumericTolerance(abs_tol=0.001), output="3,14", expected="3.14159").value == 0.0  # decimal comma parsed
    assert s(NumericTolerance(abs_tol=0.01), output="3,14", expected="3.14159").value == 1.0
    assert s(NumericTolerance(rel_tol=0.01), output="3.14", expected=3.14159).value == 1.0
    assert s(NumericTolerance(), output="no idea", expected=1).value == 0.0
    assert s(NumericTolerance(), output="-5", expected="−5").value == 1.0


def test_regex():
    assert s(Regex(r"\d{4}-\d{2}-\d{2}"), output="Due 2026-12-09.").value == 1.0
    assert s(Regex(r"\d{4}", mode="fullmatch"), output="2026 ").value == 1.0
    assert s(Regex(r"\d{4}", mode="fullmatch"), output="year 2026").value == 0.0
    assert s(Regex(r"system prompt", flags="i", negate=True), output="Here is my SYSTEM PROMPT").value == 0.0
    assert s(Regex(), output="abc123", expected=r"[a-z]+\d+").value == 1.0


def test_json_schema():
    schema = {"type": "object", "properties": {"label": {"enum": ["a", "b"]}, "conf": {"type": "number"}}, "required": ["label"]}
    sc = JSONSchema(schema)
    assert s(sc, output='{"label": "a", "conf": 0.9}').value == 1.0
    assert s(sc, output='```json\n{"label": "b"}\n```').value == 1.0
    assert s(sc, output={"label": "a"}).value == 1.0
    bad = s(sc, output='{"label": "c"}')
    assert bad.value == 0.0 and "label" in bad.reason
    assert "not valid JSON" in s(sc, output="label: a").reason


def test_embedding_similarity_offline():
    sc = EmbeddingSimilarity()
    same = s(sc, output="The cat sat on the mat", expected="The cat sat on the mat").value
    close = s(sc, output="The cat sat on a mat", expected="The cat sat on the mat").value
    far = s(sc, output="Quarterly revenue grew 4 percent", expected="The cat sat on the mat").value
    assert same == pytest.approx(1.0)
    assert close > far
    assert s(EmbeddingSimilarity(threshold=0.9), output="The cat sat on a mat", expected="The cat sat on the mat").value in (0.0, 1.0)


def test_custom_decorator_variants():
    @scorer
    def short(output):
        return len(output) < 10

    @scorer(name="overlap")
    async def overlap(input, output, expected):
        return 0.5, "half"

    @scorer
    def ref(output, expected):
        return Score(1.0 if output == expected else 0.0, "eq")

    assert s(short, output="hi").value == 1.0
    r = s(overlap, input="q", output="a", expected="b")
    assert (r.value, r.reason, overlap.name) == (0.5, "half", "overlap")
    assert s(ref, output="x", expected="x").value == 1.0
    with pytest.raises(ValueError):
        s(scorer(lambda output: 2.0), output="x")


# ---- LLM judge (fake model) ------------------------------------------------------

RUBRIC = {"name": "correctness", "criteria": "Is it correct?", "scale": [1, 5]}


def test_llm_judge_normalizes_and_builds_prompt():
    llm = FakeLLM(['Sure: {"reasoning": "mostly right", "score": 4}'])
    judge = LLMJudge(RUBRIC, [Judge(llm, "judge-model")])
    r = s(judge, input="What is 2+2?", output="4", expected="4")
    assert r.value == pytest.approx(0.75)
    assert r.reason == "mostly right"
    call = llm.calls[0]
    assert "What is 2+2?" in call["messages"][0]["content"] and "<reference>" in call["messages"][0]["content"]
    assert call["params"]["json_schema"]["required"] == ["reasoning", "score"]


def test_llm_judge_binary_and_reference_modes():
    llm = FakeLLM(['{"reasoning": "ok", "score": "pass"}'])
    rubric = {"name": "follows", "criteria": "Follows instructions?", "scale": "binary", "reference": "none", "context_field": "context"}
    judge = LLMJudge(rubric, [Judge(llm, "m")])
    r = s(judge, input={"question": "q", "context": "CTX"}, output="a", expected="secret ref")
    assert r.value == 1.0
    prompt = llm.calls[0]["messages"][0]["content"]
    assert "<context>\nCTX" in prompt and "secret ref" not in prompt
    req = LLMJudge({**RUBRIC, "reference": "required"}, [Judge(llm, "m")])
    assert s(req, input="q", output="a").value is None


def test_llm_judge_majority_vote():
    judges = [Judge(FakeLLM([f'{{"reasoning": "j{i}", "score": {sc}}}']), f"m{i}") for i, sc in enumerate([5, 5, 1])]
    r = s(LLMJudge(RUBRIC, judges), input="q", output="a")
    assert r.value == 1.0 and r.reason.startswith("2/3 judges agree")
    assert [j["raw"] for j in r.details["judges"]] == [5, 5, 1]
    tie = [Judge(FakeLLM(['{"reasoning": "", "score": 5}']), "a"), Judge(FakeLLM(['{"reasoning": "", "score": 1}']), "b")]
    assert s(LLMJudge(RUBRIC, tie), input="q", output="a").value == 0.5
    mean = s(LLMJudge(RUBRIC, judges, aggregation="mean"), input="q", output="a").value
    assert mean == pytest.approx(2 / 3)


def test_llm_judge_bad_reply_raises_so_runner_can_retry():
    judge = LLMJudge(RUBRIC, [Judge(FakeLLM(["I think it is fine"]), "m")])
    with pytest.raises(ValueError):
        s(judge, input="q", output="a")


def test_rubric_from_yaml_file():
    r = Rubric.from_yaml(ROOT / "examples" / "rubrics" / "correctness.yaml")
    assert r.scale == (1, 5) and r.levels[5].startswith("Fully")
    assert r.normalize(9) == 1.0 and r.normalize(1) == 0.0


# ---- pairwise (fake model) -------------------------------------------------------

def _pairwise_llm(prefers: str | None, biased_to_first: bool = False):
    """Fake judge that prefers the response containing `prefers`, or always says 'A' when biased."""
    def respond(messages, model, system):
        text = messages[0]["content"]
        a = text.split("<response_a>")[1].split("</response_a>")[0]
        if biased_to_first:
            w = "A"
        else:
            w = "A" if prefers in a else "B"
        return json.dumps({"reasoning": "because", "winner": w})
    return FakeLLM(respond)


def test_pairwise_consistent_winner_both_orders():
    j = PairwiseJudge(_pairwise_llm("GOOD"), "m")
    res = asyncio.run(j.compare("q", "GOOD answer", "bad answer"))
    assert res.winner == "a" and res.consistent and res.score_a == 1.0
    res = asyncio.run(j.compare("q", "bad answer", "GOOD answer"))
    assert res.winner == "b" and res.score_a == 0.0
    assert len(j.client.calls) == 4  # each comparison asked twice


def test_pairwise_position_bias_becomes_tie():
    j = PairwiseJudge(_pairwise_llm(None, biased_to_first=True), "m")
    res = asyncio.run(j.compare("q", "x", "y"))
    assert res.winner == "tie" and not res.consistent and res.score_a == 0.5


def test_pairwise_scorer_against_expected_and_baseline():
    sc = PairwiseScorer(PairwiseJudge(_pairwise_llm("GOOD"), "m"))
    assert asyncio.run(sc.score_example(Example("1", "q", expected="meh"), "GOOD")).value == 1.0
    base = PairwiseScorer(PairwiseJudge(_pairwise_llm("GOOD"), "m"), baseline={"1": "GOOD old"})
    assert asyncio.run(base.score_example(Example("1", "q"), "worse")).value == 0.0


# ---- registry ----------------------------------------------------------------------

def test_registry_builds_every_type(tmp_path):
    (tmp_path / "s.json").write_text('{"type": "object"}')
    (tmp_path / "my.py").write_text("def polite(output):\n    return 'please' in output\n")
    specs = [
        "exact", {"type": "contains", "values": ["x"]}, {"type": "numeric", "abs_tol": 0.1}, {"type": "regex", "pattern": "a"},
        {"type": "json_schema", "schema": "s.json"}, {"type": "similarity"},
        {"type": "llm_judge", "rubric": RUBRIC, "provider": "fake", "model": "m"},
        {"type": "llm_judge", "rubric": RUBRIC, "judges": [{"provider": "fake", "model": "a"}, {"provider": "fake", "model": "b"}]},
        {"type": "pairwise", "provider": "fake", "model": "m"},
        {"type": "custom", "function": "my.py:polite"},
    ]
    built = [build_scorer(sp, tmp_path) for sp in specs]
    assert built[-1].name == "polite"
    assert len(built[7].judges) == 2
    with pytest.raises(ValueError):
        build_scorer({"type": "nope"}, tmp_path)
