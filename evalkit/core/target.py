"""Targets: the thing under test. A Python function, an HTTP endpoint or a prompt + model."""

from __future__ import annotations

import asyncio
import inspect
import os
import re
from abc import ABC, abstractmethod
from typing import Any, Callable

import httpx

from evalkit.core.dataset import canonical_json, short_hash
from evalkit.llm.base import LLMClient


class NonRetryableError(Exception):
    """Raise from a target to fail an example immediately, without retries."""


class Target(ABC):
    name: str

    @property
    @abstractmethod
    def version(self) -> str:
        """Identifies the behaviour of the target. Part of the cache key."""

    @abstractmethod
    async def __call__(self, input: Any) -> Any: ...


class FunctionTarget(Target):
    """Wraps a sync or async Python function. Sync functions run in a thread so they can run concurrently."""

    def __init__(self, fn: Callable[[Any], Any], name: str | None = None, version: str | None = None):
        self.fn = fn
        self.name = name or getattr(fn, "__qualname__", "function")
        self._version = version

    @property
    def version(self) -> str:
        # Hash the whole module file, not just the function: module-level constants
        # (prompts, rules) change behaviour too. Code in *other* modules is not covered;
        # pass `version=` explicitly if the function depends on it.
        if self._version:
            return self._version
        try:
            file = inspect.getsourcefile(self.fn)
            src = open(file, encoding="utf-8").read() if file else inspect.getsource(self.fn)
        except (OSError, TypeError):
            src = ""
        qualname = f"{getattr(self.fn, '__module__', '')}.{getattr(self.fn, '__qualname__', self.name)}"
        return short_hash(f"{qualname}\x00{src}")

    async def __call__(self, input: Any) -> Any:
        if inspect.iscoroutinefunction(self.fn):
            return await self.fn(input)
        return await asyncio.to_thread(self.fn, input)


_ENV = re.compile(r"\$\{([A-Z0-9_]+)\}")


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV.sub(lambda m: os.environ.get(m.group(1), ""), value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def render_template(template: Any, input: Any) -> Any:
    """Replace `{{input}}` and `{{input.field}}` in strings (recursively in dicts/lists).

    A string that is exactly `{{input}}` is replaced by the raw input value (keeps its type).
    """
    if isinstance(template, dict):
        return {k: render_template(v, input) for k, v in template.items()}
    if isinstance(template, list):
        return [render_template(v, input) for v in template]
    if not isinstance(template, str):
        return template
    if template.strip() == "{{input}}":
        return input

    def lookup(m: re.Match) -> str:
        path = m.group(1).split(".")[1:]
        value: Any = input
        for part in path:
            value = value[int(part)] if isinstance(value, list) else value[part]
        return value if isinstance(value, str) else canonical_json(value)

    return re.sub(r"\{\{\s*(input(?:\.[\w-]+)*)\s*\}\}", lookup, template)


def extract_path(data: Any, path: str | None) -> Any:
    """Follow a dotted path like `choices.0.message.content`."""
    if not path:
        return data
    for part in path.split("."):
        data = data[int(part)] if isinstance(data, list) else data[part]
    return data


class HTTPTarget(Target):
    def __init__(
        self,
        url: str,
        *,
        method: str = "POST",
        headers: dict[str, str] | None = None,
        body: Any = None,
        response_path: str | None = None,
        name: str | None = None,
        version: str | None = None,
        client: httpx.AsyncClient | None = None,
    ):
        self.url = url
        self.method = method.upper()
        self.headers = headers or {}
        self.body = body if body is not None else {"input": "{{input}}"}
        self.response_path = response_path
        self.name = name or url
        self._version = version
        self._client = client

    @property
    def version(self) -> str:
        # Headers are left out on purpose: they usually hold credentials, not behaviour.
        return self._version or short_hash(canonical_json([self.url, self.method, self.body, self.response_path]))

    async def __call__(self, input: Any) -> Any:
        client = self._client or httpx.AsyncClient(timeout=None)
        try:
            resp = await client.request(self.method, self.url, headers=_expand_env(self.headers), json=render_template(self.body, input))
            if 400 <= resp.status_code < 500 and resp.status_code not in (408, 409, 429):
                raise NonRetryableError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            resp.raise_for_status()
            try:
                data = resp.json()
            except ValueError:
                data = resp.text
            return extract_path(data, self.response_path)
        finally:
            if self._client is None:
                await client.aclose()


class PromptTarget(Target):
    """A prompt template sent to a model. `{{input}}` / `{{input.field}}` are filled from the example."""

    def __init__(self, template: str, client: LLMClient, model: str, *, system: str | None = None, params: dict[str, Any] | None = None, name: str | None = None):
        self.template = template
        self.client = client
        self.model = model
        self.system = system
        self.params = params or {}
        self.name = name or f"prompt:{model}"

    @property
    def version(self) -> str:
        return short_hash(canonical_json([self.client.provider, self.model, self.system, self.template, self.params]))

    async def __call__(self, input: Any) -> Any:
        prompt = render_template(self.template, input)
        if not isinstance(prompt, str):
            prompt = canonical_json(prompt)
        return await self.client.complete([{"role": "user", "content": prompt}], model=self.model, system=self.system, **self.params)
