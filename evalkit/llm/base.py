"""Minimal provider-neutral LLM client interface, plus a fake for tests."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Sequence


class LLMClient(ABC):
    provider: str = "abstract"

    @abstractmethod
    async def complete(self, messages: Sequence[dict[str, str]], *, model: str, system: str | None = None, **params: Any) -> str:
        """Return the assistant's text for a list of {'role', 'content'} messages."""


class FakeLLM(LLMClient):
    """Deterministic stand-in for a real model.

    `responses` is either a list (returned in order, cycling) or a function
    `(messages, model, system) -> str`. Every call is recorded in `.calls`.
    """

    provider = "fake"

    def __init__(self, responses: Sequence[str] | Callable[..., str] = ("ok",)):
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    async def complete(self, messages, *, model="fake", system=None, **params):
        self.calls.append({"messages": list(messages), "model": model, "system": system, "params": params})
        if callable(self.responses):
            return self.responses(messages=messages, model=model, system=system)
        return self.responses[(len(self.calls) - 1) % len(self.responses)]
