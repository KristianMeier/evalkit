"""Output cache keyed on (target version, input). Errors are never cached."""

from __future__ import annotations

import hashlib
from typing import Any

from evalkit.core.dataset import canonical_json


def cache_key(target_version: str, input: Any) -> str:
    return hashlib.sha256(f"{target_version}\x00{canonical_json(input)}".encode("utf-8")).hexdigest()


class Cache:
    def __init__(self, store):
        self.store = store
        self.hits = 0
        self.misses = 0

    def get(self, target_version: str, input: Any) -> tuple[bool, Any]:
        hit, value = self.store.cache_get(cache_key(target_version, input))
        if hit:
            self.hits += 1
        else:
            self.misses += 1
        return hit, value

    def set(self, target_version: str, input: Any, output: Any) -> None:
        self.store.cache_set(cache_key(target_version, input), output)
