"""LLM clients. Real providers are only constructed when a config asks for them."""

from __future__ import annotations

from typing import Any

from evalkit.llm.base import FakeLLM, LLMClient


def build_client(provider: str, options: dict[str, Any] | None = None) -> LLMClient:
    options = dict(options or {})
    if provider == "fake":
        return FakeLLM(options.get("responses", ["ok"]))
    if provider == "anthropic":
        from evalkit.llm.providers import AnthropicLLM
        return AnthropicLLM(**options)
    if provider in ("openai", "openai-compat"):
        from evalkit.llm.providers import OpenAICompatLLM
        return OpenAICompatLLM(**options)
    raise ValueError(f"Unknown LLM provider {provider!r} (known: anthropic, openai-compat, fake)")


__all__ = ["LLMClient", "FakeLLM", "build_client"]
