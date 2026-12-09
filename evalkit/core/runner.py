"""Runs a target against a dataset with scorers: bounded concurrency, retries with backoff, cache and resume."""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Sequence

from evalkit.core.cache import Cache
from evalkit.core.dataset import Dataset, Example
from evalkit.core.target import NonRetryableError, Target
from evalkit.scorers.base import Score, Scorer
from evalkit.store.sqlite import ResultRecord, SQLiteStore


@dataclass
class RunnerConfig:
    concurrency: int = 8
    max_retries: int = 3          # retries after the first attempt
    backoff_base: float = 0.5     # seconds; doubles per attempt, with jitter
    backoff_max: float = 30.0
    timeout: float | None = 120.0  # per target call
    use_cache: bool = True


@dataclass
class RunResult:
    run_id: str
    results: list[ResultRecord]
    scorer_names: list[str]
    resumed: bool = False
    skipped: int = 0              # examples already done before a resume
    cache_hits: int = 0

    @property
    def errors(self) -> int:
        return sum(1 for r in self.results if r.error)

    def values(self, scorer: str) -> list[float]:
        return [v for r in self.results if (v := r.score(scorer)) is not None]


class ResumeMismatch(Exception):
    pass


class Runner:
    def __init__(
        self,
        target: Target,
        dataset: Dataset,
        scorers: Sequence[Scorer],
        store: SQLiteStore,
        config: RunnerConfig | None = None,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        on_result: Callable[[ResultRecord], None] | None = None,
    ):
        names = [s.name for s in scorers]
        if len(set(names)) != len(names):
            raise ValueError(f"Scorer names must be unique, got {names}")
        self.target = target
        self.dataset = dataset.scored()
        self.scorers = list(scorers)
        self.store = store
        self.config = config or RunnerConfig()
        self.cache = Cache(store)
        self._sleep = sleep
        self._on_result = on_result

    # ---- retries ------------------------------------------------------------
    def _backoff(self, attempt: int) -> float:
        base = min(self.config.backoff_max, self.config.backoff_base * 2 ** (attempt - 1))
        return base * (0.5 + random.random() / 2)

    async def _with_retries(self, fn: Callable[[], Awaitable[Any]]) -> tuple[Any, str | None, int]:
        attempt = 0
        while True:
            attempt += 1
            try:
                coro = fn()
                value = await (asyncio.wait_for(coro, self.config.timeout) if self.config.timeout else coro)
                return value, None, attempt
            except asyncio.CancelledError:
                raise
            except NonRetryableError as e:
                return None, f"NonRetryableError: {e}", attempt
            except Exception as e:  # noqa: BLE001 - any target failure is retried
                if attempt > self.config.max_retries:
                    return None, f"{type(e).__name__}: {e}".strip(), attempt
                await self._sleep(self._backoff(attempt))

    # ---- one example --------------------------------------------------------
    async def _run_example(self, ex: Example, sem: asyncio.Semaphore) -> ResultRecord:
        async with sem:
            start = time.perf_counter()
            cached = False
            attempts = 0
            output, error = None, None
            if self.config.use_cache:
                cached, output = self.cache.get(self.target.version, ex.input)
            if not cached:
                output, error, attempts = await self._with_retries(lambda: self.target(ex.input))
                if error is None and self.config.use_cache:
                    self.cache.set(self.target.version, ex.input, output)
            latency_ms = (time.perf_counter() - start) * 1000

            scores: dict[str, tuple[float | None, str, dict]] = {}
            for scorer in self.scorers:
                if error is not None:
                    scores[scorer.name] = (0.0, f"target failed: {error}", {})
                    continue
                s, s_err, _ = await self._with_retries(lambda: scorer.score_example(ex, output))
                if s_err is not None:
                    scores[scorer.name] = (None, f"scorer failed: {s_err}", {})
                else:
                    assert isinstance(s, Score)
                    scores[scorer.name] = (s.value, s.reason, s.details)

            rec = ResultRecord(
                example_id=ex.id, input=ex.input, output=output, expected=ex.expected, metadata=ex.metadata,
                error=error, latency_ms=latency_ms, cached=cached, attempts=attempts, scores=scores,
            )
            # Saved immediately, so an interrupted run can be resumed.
            self.store.save_result(self._run_id, rec)
            if self._on_result:
                self._on_result(rec)
            return rec

    # ---- whole run ------------------------------------------------------------
    async def run(self, *, name: str | None = None, experiment: str | None = None, resume: str | bool | None = None,
                  config_dict: dict[str, Any] | None = None, force: bool = False) -> RunResult:
        done: set[str] = set()
        resumed = False
        run = None
        if resume:
            run = self.store.find_resumable(self.target.version, self.dataset.hash, name) if resume is True else self.store.resolve_run(resume)
            if run is not None:
                if not force and (run.target_version != self.target.version or run.dataset_hash != self.dataset.hash):
                    raise ResumeMismatch(
                        f"Run {run.id} was made with target {run.target_version} / dataset {run.dataset_hash}; "
                        f"now {self.target.version} / {self.dataset.hash}. Use force to resume anyway."
                    )
                done = self.store.completed_example_ids(run.id)
                resumed = True
        if run is None:
            self._run_id = self.store.create_run(
                name=name, experiment=experiment, target_name=self.target.name, target_version=self.target.version,
                dataset_name=self.dataset.name, dataset_hash=self.dataset.hash, dataset_size=len(self.dataset),
                scorers=[s.name for s in self.scorers], config=config_dict or {},
            )
        else:
            self._run_id = run.id
            self.store.set_status(run.id, "running")

        todo = [ex for ex in self.dataset if ex.id not in done]
        sem = asyncio.Semaphore(max(1, self.config.concurrency))
        tasks = [asyncio.create_task(self._run_example(ex, sem)) for ex in todo]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.store.set_status(self._run_id, "interrupted")
            raise
        self.store.set_status(self._run_id, "completed")
        return RunResult(
            run_id=self._run_id, results=self.store.load_results(self._run_id), scorer_names=[s.name for s in self.scorers],
            resumed=resumed, skipped=len(done), cache_hits=self.cache.hits,
        )
