import asyncio
import json

import numpy as np
import pytest

from evalkit import Dataset, FunctionTarget, Runner, SQLiteStore
from evalkit.cli import main
from evalkit.compare import compare_runs, format_markdown
from evalkit.scorers import ExactMatch
from evalkit.stats.bootstrap import bootstrap_ci
from evalkit.stats.significance import paired_comparison, sign_flip_p_value


def test_bootstrap_ci_contains_mean_and_shrinks_with_n():
    rng = np.random.default_rng(1)
    small = bootstrap_ci(rng.binomial(1, 0.7, 30))
    large = bootstrap_ci(rng.binomial(1, 0.7, 3000))
    assert small["low"] <= small["mean"] <= small["high"]
    assert (large["high"] - large["low"]) < (small["high"] - small["low"])
    assert large["low"] < 0.7 < large["high"]


def test_bootstrap_ci_edge_cases():
    assert bootstrap_ci([])["n"] == 0
    one = bootstrap_ci([0.4])
    assert one["low"] == one["high"] == 0.4
    assert bootstrap_ci([1, 1, 1])["degenerate"]


def test_bootstrap_coverage_is_roughly_nominal():
    rng = np.random.default_rng(7)
    hits = 0
    for i in range(200):
        ci = bootstrap_ci(rng.binomial(1, 0.6, 80), n_resamples=2000, seed=i)
        hits += ci["low"] <= 0.6 <= ci["high"]
    assert 0.88 <= hits / 200 <= 0.99


def test_sign_flip_exact_values():
    # 5 equal-sign differences: only the all-plus and all-minus assignments are as extreme -> 2/32
    assert sign_flip_p_value(np.array([-1.0] * 5 + [0.0] * 10)) == pytest.approx(2 / 32)
    assert sign_flip_p_value(np.zeros(10)) == 1.0
    assert sign_flip_p_value(np.array([1.0, -1.0])) == 1.0


def test_sign_flip_false_positive_rate():
    rng = np.random.default_rng(3)
    p = [sign_flip_p_value(rng.normal(0, 1, 40), n_resamples=2000, seed=i) for i in range(300)]
    assert 0.02 <= np.mean(np.array(p) < 0.05) <= 0.09


def test_paired_comparison_uses_shared_ids():
    a = {"1": 1.0, "2": 1.0, "3": 0.0, "only_a": 1.0}
    b = {"1": 0.0, "2": 1.0, "3": 0.0, "only_b": 0.0}
    r = paired_comparison(a, b)
    assert r.n == 3 and r.diff == pytest.approx(-1 / 3)
    assert r.low <= r.diff <= r.high


def _store_with_runs(tmp_path, base_fn, cand_fn, n=30):
    store = SQLiteStore(tmp_path / "c.db")
    ds = Dataset([{"id": f"e{i:02d}", "input": i, "expected": str(i % 3)} for i in range(n)])
    asyncio.run(Runner(FunctionTarget(base_fn, version="a"), ds, [ExactMatch()], store).run(name="base"))
    asyncio.run(Runner(FunctionTarget(cand_fn, version="b"), ds, [ExactMatch()], store).run(name="cand"))
    return store


def test_compare_flags_real_regression(tmp_path):
    store = _store_with_runs(tmp_path, lambda x: str(x % 3), lambda x: str(x % 3) if x % 2 else "wrong")
    c = compare_runs(store, "base", "cand")
    s = c.scorers[0]
    assert s.regression and c.regressed == ["exact"]
    assert len(s.worse) == 15 and not s.better
    assert s.stats.high < 0  # whole CI below zero
    md = format_markdown(c)
    assert "regression detected" in md and "`e00`" in md and "[" in md  # CI shown


def test_compare_small_change_is_not_a_regression(tmp_path):
    store = _store_with_runs(tmp_path, lambda x: str(x % 3), lambda x: "wrong" if x == 0 else str(x % 3))
    c = compare_runs(store, "base", "cand")
    assert not c.regressed and len(c.scorers[0].worse) == 1


def test_compare_threshold_blocks_tiny_significant_drop(tmp_path):
    store = _store_with_runs(tmp_path, lambda x: str(x % 3), lambda x: "wrong" if x < 8 else str(x % 3), n=400)
    assert compare_runs(store, "base", "cand", threshold=0.0).regressed == ["exact"]
    assert compare_runs(store, "base", "cand", threshold=0.05).regressed == []


def test_compare_cli_exit_codes(tmp_path, capsys):
    store = _store_with_runs(tmp_path, lambda x: str(x % 3), lambda x: "wrong")
    db = str(store.path)
    store.close()
    assert main(["--db", db, "compare", "base", "cand"]) == 1
    assert "REGRESSION" in capsys.readouterr().out
    assert main(["--db", db, "compare", "cand", "base", "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["scorers"][0]["improvement"] is True
    assert main(["--db", db, "compare", "base", "nope"]) == 2
