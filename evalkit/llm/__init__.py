"""LLM clients. Real providers are only constructed when a config asks for them."""

from __future__ import annotations

from typing import Any

from evalkit.llm.base import FakeLLM, LLMClient


def build_client(provider: str, options: dict[str, Any] | None = None) -> LLMClient:
    options = options or {}
    if provider == "fake":
        return FakeLLM(options.get("responses", ["ok"]))
    raise ValueError(f"Unknown LLM provider {provider!r}")


__all__ = ["LLMClient", "FakeLLM", "build_client"]
