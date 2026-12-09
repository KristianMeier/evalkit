"""evalkit: test prompts, models and LLM systems against datasets, with uncertainty on every number."""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Sequence

from evalkit.core.dataset import Dataset, Example
from evalkit.core.runner import RunResult, Runner, RunnerConfig
from evalkit.core.target import FunctionTarget, HTTPTarget, NonRetryableError, PromptTarget, Target
from evalkit.scorers import Score, Scorer
from evalkit.store.sqlite import SQLiteStore

try:  # single source of truth: the version in pyproject.toml
    from importlib.metadata import PackageNotFoundError, version as _pkg_version

    __version__ = _pkg_version("evalkit-ci")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0.0.0+unknown"


def evaluate(
    target: Target | Callable[[Any], Any],
    dataset: Dataset | str | Sequence[dict[str, Any]],
    scorers: Sequence[Scorer],
    *,
    name: str | None = None,
    experiment: str | None = None,
    db: str | None = None,
    resume: str | bool | None = None,
    **runner_options: Any,
) -> RunResult:
    """Python API: run `target` on `dataset`, score it and store the run. Returns the RunResult."""
    if not isinstance(target, Target):
        target = FunctionTarget(target)
    if isinstance(dataset, str):
        dataset = Dataset.from_jsonl(dataset)
    elif not isinstance(dataset, Dataset):
        dataset = Dataset(dataset)
    store = SQLiteStore(db)
    try:
        runner = Runner(target, dataset, scorers, store, RunnerConfig(**runner_options))
        return asyncio.run(runner.run(name=name, experiment=experiment, resume=resume))
    finally:
        store.close()


__all__ = [
    "Dataset", "Example", "Target", "FunctionTarget", "HTTPTarget", "PromptTarget", "NonRetryableError",
    "Score", "Scorer", "Runner", "RunnerConfig", "RunResult", "SQLiteStore", "evaluate", "__version__",
]
