"""Real LLM providers. Constructed only when a config asks for them; never used in unit tests."""

from __future__ import annotations

import os
from typing import Any, Sequence

import httpx

from evalkit.core.target import NonRetryableError
from evalkit.llm.base import LLMClient


class AnthropicLLM(LLMClient):
    """Claude via the official `anthropic` SDK (install with `pip install evalkit[anthropic]`).

    Credentials come from the environment (ANTHROPIC_API_KEY or an `ant auth login` profile).
    The SDK retries rate limits and 5xx itself.
    """

    provider = "anthropic"

    def __init__(self, *, max_tokens: int = 16000, effort: str | None = None, client: Any = None):
        if client is None:
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover
                raise ImportError("Install the Anthropic extra: pip install 'evalkit[anthropic]'") from e
            client = anthropic.AsyncAnthropic()
        self._client = client
        self.max_tokens = max_tokens
        self.effort = effort

    async def complete(self, messages: Sequence[dict[str, str]], *, model: str, system: str | None = None,
                       json_schema: dict | None = None, **params: Any) -> str:
        output_config = dict(params.pop("output_config", None) or {})
        if json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
        if self.effort and "effort" not in output_config:
            output_config["effort"] = self.effort
        kwargs: dict[str, Any] = {"model": model, "max_tokens": params.pop("max_tokens", self.max_tokens), "messages": list(messages), **params}
        if system:
            kwargs["system"] = system
        if output_config:
            kwargs["output_config"] = output_config
        resp = await self._client.messages.create(**kwargs)
        if resp.stop_reason == "refusal":
            raise NonRetryableError(f"model refused (category: {getattr(resp.stop_details, 'category', None)})")
        return "".join(b.text for b in resp.content if b.type == "text")


class OpenAICompatLLM(LLMClient):
    """Any endpoint that speaks the OpenAI chat-completions format (OpenAI, a local gateway, Ollama, vLLM, ...)."""

    provider = "openai-compat"

    def __init__(self, *, base_url: str | None = None, api_key_env: str = "OPENAI_API_KEY", timeout: float = 120.0, client: httpx.AsyncClient | None = None):
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key_env = api_key_env
        self._client = client
        self.timeout = timeout

    async def complete(self, messages, *, model, system=None, json_schema=None, **params):
        msgs = ([{"role": "system", "content": system}] if system else []) + list(messages)
        headers = {}
        if key := os.environ.get(self.api_key_env):
            headers["Authorization"] = f"Bearer {key}"
        client = self._client or httpx.AsyncClient(timeout=self.timeout)
        try:
            resp = await client.post(f"{self.base_url}/chat/completions", headers=headers, json={"model": model, "messages": msgs, **params})
            if 400 <= resp.status_code < 500 and resp.status_code not in (408, 409, 429):
                raise NonRetryableError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"] or ""
        finally:
            if self._client is None:
                await client.aclose()
