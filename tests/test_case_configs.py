"""The phase-8 case configs must load and run. Here with a fake model: unit tests never call real APIs."""

import asyncio
import json
import shutil
from pathlib import Path

import pytest

from evalkit.core.config import load_config
from evalkit.core.runner import Runner
from evalkit.store.sqlite import SQLiteStore

ROOT = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("version", ["v1", "v2", "v3", "v4", "v5"])
def test_case_config_runs_with_a_fake_model(tmp_path, version):
    case = tmp_path / "support-prompt"
    shutil.copytree(ROOT / "support-prompt", case)
    shutil.copytree(ROOT / "rubrics", tmp_path / "rubrics")
    cfg_file = case / f"{version}.yaml"
    text = cfg_file.read_text(encoding="utf-8").replace("provider: anthropic", "provider: fake")
    reply = json.dumps({"reasoning": "fine", "score": 4})
    text = text.replace("provider: fake\n", f"provider: fake\n  client: {{responses: ['{reply}']}}\n", 1)
    text = text.replace("{provider: fake, model: claude-haiku-5-5}",
                        "{provider: fake, model: claude-haiku-5-5, client: {responses: ['" + reply + "']}}")
    cfg_file.write_text(text, encoding="utf-8")
    cfg = load_config(cfg_file)
    assert len(cfg.dataset) == 40 and cfg.target.name == "support-prompt"
    if version != "v1":
        assert "{{input.question}}" in cfg.target.template
    res = asyncio.run(Runner(cfg.target, cfg.dataset, cfg.scorers, SQLiteStore(tmp_path / "c.db")).run(name=version))
    assert res.errors == 0
    assert res.values("quality") == [0.75] * 40  # the fake judge's 4 on a 1-5 scale
    assert len(res.values("facts_mentioned")) == 40


def test_case_versions_differ_in_prompt_only():
    versions = {}
    for v in ["v1", "v2", "v3", "v4", "v5"]:
        raw = load_config.__globals__["yaml"].safe_load((ROOT / "support-prompt" / f"{v}.yaml").read_text(encoding="utf-8"))
        versions[v] = raw
    for v, raw in versions.items():
        assert raw["scorers"] == versions["v1"]["scorers"] and raw["dataset"] == "questions.jsonl"
        assert raw["target"]["model"] == "claude-haiku-5-5"
    assert "context" not in versions["v5"]["target"]["template"]  # the deliberate regression drops the facts
