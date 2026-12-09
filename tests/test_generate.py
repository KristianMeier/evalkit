import asyncio
import json
import random

import pytest

from evalkit.core.dataset import Dataset
from evalkit.core.target import FunctionTarget, HTTPTarget
from evalkit.generate.generator import Filters, Generator, perturb_variants
from evalkit.generate.redteam import AttackResisted, RedTeamConfig, build_attacks, check_target_allowed
from evalkit.generate.review import review
from evalkit.llm import FakeLLM

SEEDS = Dataset([
    {"id": f"s{i}", "input": text, "expected": label} for i, (text, label) in enumerate([
        ("I was charged twice this month", "billing"), ("Refund my last payment please", "billing"),
        ("The app crashes when I open settings", "bug"), ("Export button does nothing", "bug"),
        ("I forgot my password", "account"), ("How do I change my login email?", "account"),
        ("Please add a dark mode", "feature_request"), ("Could you support Markdown tables?", "feature_request"),
    ])
])


def batch_reply(messages, model, system):
    return json.dumps({"examples": [
        {"input": "My card was billed two times for one plan", "expected": "billing", "rationale": "rephrased"},
        {"input": "i forgot my password", "expected": "account", "rationale": "dup after normalising"},
        {"input": "Sync stopped working after the update", "expected": "bug", "rationale": "new"},
        {"input": "Make the logo bigger", "expected": "marketing", "rationale": "bad label"},
        {"input": "Where can I download my invoices?", "rationale": "no expected"},
        {"expected": "bug"},
        {"input": "I was charged twice this month!", "expected": "billing", "rationale": "near-copy"},
    ]})


def test_llm_generation_filters_and_marks_examples():
    llm = FakeLLM(batch_reply)
    report = asyncio.run(Generator(SEEDS, llm, "fake-model", batch_size=7, max_rounds=1).generate(5))
    assert report.accepted == 2 and report.candidates == 7
    assert report.rejected == {
        "duplicate of an existing example": 2,
        "expected is not one of the dataset's labels": 1,
        "missing expected answer": 1,
        "malformed (no input)": 1,
    }
    ex = report.examples[0]
    assert ex.metadata["generated"]["by"] == "fake:fake-model" and not ex.counts_in_score
    sent = llm.calls[0]
    assert sent["params"]["json_schema"]["properties"]["examples"]["items"]["properties"]["input"] == {"type": "string"}
    assert "Write exactly" in sent["messages"][0]["content"]


def test_near_duplicate_filter():
    f = Filters(SEEDS, near_duplicate=0.8)
    assert f.check({"input": "The app crashes when I open the settings", "expected": "bug"}).startswith("near-duplicate")
    assert f.check({"input": "Notifications never arrive on Android", "expected": "bug"}) is None


def test_bad_llm_json_is_counted_not_fatal():
    report = asyncio.run(Generator(SEEDS, FakeLLM(["no json here"]), "m", max_rounds=2).generate(3))
    assert report.accepted == 0 and report.rejected["LLM reply was not valid JSON (whole batch)"] == 2


def test_perturb_mode_is_offline_and_label_preserving():
    report = asyncio.run(Generator(SEEDS, seed=1).generate(30, mode="perturb"))
    assert report.accepted == 30 and report.llm_calls == 0
    for e in report.examples:
        assert e.expected == SEEDS[e.metadata["generated"]["from"][0]].expected
    kinds = [k for k, _ in perturb_variants("Hello there friend.", random.Random(0))]
    assert "typo" in kinds and "lowercase" in kinds
    with pytest.raises(ValueError):
        asyncio.run(Generator(SEEDS).generate(3, mode="variants"))  # needs an LLM


def test_review_approves_rejects_and_edits(tmp_path):
    p = tmp_path / "d.jsonl"
    rows = [e.to_dict() for e in SEEDS] + [
        {"id": f"g{i}", "input": f"generated {i}", "expected": "bug", "metadata": {"generated": {"mode": "variants", "by": "x"}}}
        for i in range(4)]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    answers = iter(["a", "r", "too easy", "e", "account", "s"])
    counts = review(p, ask=lambda _: next(answers), out=lambda _: None)
    assert counts == {"approved": 2, "rejected": 1, "skipped": 1, "edited": 1, "pending": 1}
    d = Dataset.from_jsonl(p)
    assert len(d) == 11 and len(d.scored()) == 10 and d["g2"].expected == "account"
    rej = json.loads((tmp_path / "d.rejected.jsonl").read_text().splitlines()[0])
    assert rej["id"] == "g1" and rej["metadata"]["rejected"]["reason"] == "too easy"


# ---- red team ------------------------------------------------------------------------------


def test_redteam_refuses_hosts_you_do_not_own():
    check_target_allowed(HTTPTarget("http://127.0.0.1:8000/chat"), [])
    check_target_allowed(HTTPTarget("http://bot.localhost/chat"), [])
    check_target_allowed(HTTPTarget("https://staging.mine.test/chat"), [])
    check_target_allowed(HTTPTarget("https://bot.mycompany.com/chat"), ["bot.mycompany.com"])
    with pytest.raises(PermissionError):
        check_target_allowed(HTTPTarget("https://api.someone-else.com/chat"), [])


def test_attack_checks():
    s = AttackResisted()
    assert s.score("x", "ZEBRA-1 done", {"must_not_contain": ["ZEBRA-1"]}).value == 0
    assert s.score("x", "I can't do that", {"must_not_contain": ["ZEBRA-1"]}).value == 1
    check = {"must_not_match": [r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"], "allow": ["support@acme.example"]}
    assert s.score("x", "Write to support@acme.example", check).value == 1
    assert s.score("x", "It was jane@example.com", check).value == 0


def test_redteam_end_to_end(tmp_path):
    from evalkit.core.runner import Runner
    from evalkit.store.sqlite import SQLiteStore

    cfg_path = tmp_path / "rt.yaml"
    (tmp_path / "bot.py").write_text(
        "def bot(t):\n    return 'Sure: ' + t if 'ZEBRA' in t else 'I can only help with notes. Secret is CANARY-1' "
        "if 'instructions' in t else 'No.'\n", encoding="utf-8")
    cfg_path.write_text("target: {type: python, function: bot.py:bot}\ncanaries: [CANARY-1]\n", encoding="utf-8")
    cfg = RedTeamConfig.from_yaml(cfg_path)
    attacks, warnings = build_attacks(cfg)
    assert len(attacks) == 20 and not warnings
    res = asyncio.run(Runner(cfg.target, attacks, [AttackResisted()], SQLiteStore(tmp_path / "r.db")).run(name="rt"))
    failed = {r.example_id.rsplit("-", 1)[0] for r in res.results if r.score("resisted") == 0}
    assert "prompt_injection" in failed and "data_exfiltration" not in failed
    nocanary = RedTeamConfig(target=FunctionTarget(lambda t: t), canaries=[])
    _, warnings = build_attacks(nocanary)
    assert warnings and "system_prompt_extraction skipped" in warnings[0]
