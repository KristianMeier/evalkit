import asyncio

import pytest

from evalkit import Dataset, FunctionTarget, NonRetryableError, Runner, RunnerConfig, SQLiteStore
from evalkit.scorers import ExactMatch


def make_dataset(n=10):
    return Dataset([{"id": f"e{i}", "input": i, "expected": str(i * 2)} for i in range(n)], name="double")


async def no_sleep(_):
    return None


@pytest.fixture
def store(tmp_path):
    s = SQLiteStore(tmp_path / "t.db")
    yield s
    s.close()


def run(runner, **kw):
    return asyncio.run(runner.run(**kw))


# ---- retries -----------------------------------------------------------------

def test_retries_then_succeeds(store):
    calls = {}

    async def flaky(x):
        calls[x] = calls.get(x, 0) + 1
        if calls[x] < 3:
            raise ConnectionError("temporary")
        return str(x * 2)

    sleeps = []

    async def record_sleep(d):
        sleeps.append(d)

    r = Runner(FunctionTarget(flaky, version="v1"), make_dataset(3), [ExactMatch()], store,
               RunnerConfig(max_retries=3, backoff_base=1.0), sleep=record_sleep)
    res = run(r)
    assert res.errors == 0
    assert all(rec.attempts == 3 for rec in res.results)
    assert res.values("exact") == [1.0, 1.0, 1.0]
    # exponential backoff with jitter: attempt 1 -> [0.5, 1.0], attempt 2 -> [1.0, 2.0]
    assert len(sleeps) == 6
    assert all(0.5 <= d <= 2.0 for d in sleeps)
    assert max(sleeps) > 1.0 or min(sleeps) < 1.0


def test_gives_up_after_max_retries_and_scores_zero(store):
    async def broken(x):
        raise TimeoutError("down")

    r = Runner(FunctionTarget(broken, version="v1"), make_dataset(2), [ExactMatch()], store,
               RunnerConfig(max_retries=2), sleep=no_sleep)
    res = run(r)
    assert res.errors == 2
    assert all(rec.attempts == 3 for rec in res.results)
    assert res.values("exact") == [0.0, 0.0]
    assert "TimeoutError" in res.results[0].error


def test_non_retryable_error_stops_immediately(store):
    async def bad_request(x):
        raise NonRetryableError("HTTP 400")

    r = Runner(FunctionTarget(bad_request, version="v1"), make_dataset(1), [ExactMatch()], store,
               RunnerConfig(max_retries=5), sleep=no_sleep)
    res = run(r)
    assert res.results[0].attempts == 1


def test_timeout_counts_as_failure(store):
    async def slow(x):
        await asyncio.sleep(5)

    r = Runner(FunctionTarget(slow, version="v1"), make_dataset(1), [ExactMatch()], store,
               RunnerConfig(max_retries=0, timeout=0.05), sleep=no_sleep)
    res = run(r)
    assert res.errors == 1


def test_scorer_failure_is_not_counted_as_zero(store):
    class Boom(ExactMatch):
        name = "boom"

        def score(self, *a):
            raise RuntimeError("judge offline")

    r = Runner(FunctionTarget(lambda x: str(x * 2), version="v1"), make_dataset(2), [Boom(name="boom")], store,
               RunnerConfig(max_retries=1), sleep=no_sleep)
    res = run(r)
    assert res.values("boom") == []  # left out of the average, not silently 0
    assert "scorer failed" in res.results[0].scores["boom"][1]


# ---- cache -------------------------------------------------------------------

def test_cache_hits_on_second_run(store):
    n_calls = 0

    def target(x):
        nonlocal n_calls
        n_calls += 1
        return str(x * 2)

    ds = make_dataset(5)
    run(Runner(FunctionTarget(target, version="v1"), ds, [ExactMatch()], store))
    assert n_calls == 5
    res = run(Runner(FunctionTarget(target, version="v1"), ds, [ExactMatch()], store))
    assert n_calls == 5
    assert res.cache_hits == 5 and all(r.cached for r in res.results)


def test_new_target_version_misses_cache(store):
    n_calls = 0

    def target(x):
        nonlocal n_calls
        n_calls += 1
        return str(x * 2)

    ds = make_dataset(3)
    run(Runner(FunctionTarget(target, version="v1"), ds, [ExactMatch()], store))
    run(Runner(FunctionTarget(target, version="v2"), ds, [ExactMatch()], store))
    assert n_calls == 6


def test_errors_are_not_cached(store):
    n_calls = 0

    def target(x):
        nonlocal n_calls
        n_calls += 1
        raise ValueError("nope")

    ds = make_dataset(2)
    cfg = RunnerConfig(max_retries=0)
    run(Runner(FunctionTarget(target, version="v1"), ds, [ExactMatch()], store, cfg, sleep=no_sleep))
    run(Runner(FunctionTarget(target, version="v1"), ds, [ExactMatch()], store, cfg, sleep=no_sleep))
    assert n_calls == 4


def test_no_cache_option(store):
    n_calls = 0

    def target(x):
        nonlocal n_calls
        n_calls += 1
        return str(x * 2)

    ds = make_dataset(3)
    cfg = RunnerConfig(use_cache=False)
    run(Runner(FunctionTarget(target, version="v1"), ds, [ExactMatch()], store, cfg))
    run(Runner(FunctionTarget(target, version="v1"), ds, [ExactMatch()], store, cfg))
    assert n_calls == 6


# ---- resume ------------------------------------------------------------------

def test_resume_after_interruption(store):
    ds = make_dataset(10)
    calls: list[int] = []

    async def target(x):
        calls.append(x)
        if x == 6:
            raise KeyboardInterrupt  # simulates Ctrl-C mid-run
        return str(x * 2)

    cfg = RunnerConfig(concurrency=1, use_cache=False)
    r1 = Runner(FunctionTarget(target, version="v1"), ds, [ExactMatch()], store, cfg)
    with pytest.raises(KeyboardInterrupt):
        run(r1, name="nightly")
    run_id = r1._run_id
    assert store.get_run(run_id).status == "interrupted"
    assert store.completed_example_ids(run_id) == {f"e{i}" for i in range(6)}

    calls.clear()

    async def fixed(x):
        calls.append(x)
        return str(x * 2)

    r2 = Runner(FunctionTarget(fixed, version="v1"), ds, [ExactMatch()], store, cfg)
    res = run(r2, name="nightly", resume=True)
    assert res.run_id == run_id and res.resumed and res.skipped == 6
    assert sorted(calls) == [6, 7, 8, 9]  # only the missing examples
    assert len(res.results) == 10
    assert store.get_run(run_id).status == "completed"


def test_resume_retries_failed_examples(store):
    ds = make_dataset(3)
    fail = {"on": True}

    def target(x):
        if fail["on"] and x == 1:
            raise ValueError("flaky")
        return str(x * 2)

    cfg = RunnerConfig(max_retries=0, use_cache=False)
    r1 = Runner(FunctionTarget(target, version="v1"), ds, [ExactMatch()], store, cfg, sleep=no_sleep)
    res1 = run(r1)
    assert res1.errors == 1
    fail["on"] = False
    res2 = run(Runner(FunctionTarget(target, version="v1"), ds, [ExactMatch()], store, cfg), resume=res1.run_id)
    assert res2.errors == 0 and res2.skipped == 2


def test_resume_refuses_changed_target(store):
    from evalkit.core.runner import ResumeMismatch

    ds = make_dataset(2)
    r1 = Runner(FunctionTarget(lambda x: str(x), version="v1"), ds, [ExactMatch()], store)
    res = run(r1)
    with pytest.raises(ResumeMismatch):
        run(Runner(FunctionTarget(lambda x: str(x), version="v2"), ds, [ExactMatch()], store), resume=res.run_id)


# ---- concurrency -------------------------------------------------------------

def test_concurrency_limit(store):
    active = 0
    peak = 0

    async def target(x):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return str(x * 2)

    run(Runner(FunctionTarget(target, version="v1"), make_dataset(20), [ExactMatch()], store, RunnerConfig(concurrency=3)))
    assert peak == 3


def test_unapproved_generated_examples_are_skipped(store):
    ds = Dataset([
        {"id": "a", "input": 1, "expected": "2"},
        {"id": "g1", "input": 2, "expected": "4", "metadata": {"generated": True}},
        {"id": "g2", "input": 3, "expected": "6", "metadata": {"generated": True, "approved": True}},
    ])
    res = run(Runner(FunctionTarget(lambda x: str(x * 2), version="v1"), ds, [ExactMatch()], store))
    assert sorted(r.example_id for r in res.results) == ["a", "g2"]
