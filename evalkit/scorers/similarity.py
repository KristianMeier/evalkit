"""Embedding similarity between output and expected."""

from __future__ import annotations

import hashlib
import math
import os
import re
from abc import ABC, abstractmethod
from typing import Sequence

import httpx
import numpy as np

from evalkit.scorers.base import Score, Scorer


class Embedder(ABC):
    name: str = "embedder"

    @abstractmethod
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class HashingEmbedder(Embedder):
    """Offline, dependency-free embedder: hashed word and character-trigram counts.

    Captures lexical overlap, not meaning. Good for tests and as a cheap baseline;
    use a real embedding model for paraphrase-level similarity.
    """

    name = "hashing"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = np.zeros(self.dim)
        t = text.lower()
        feats = re.findall(r"\w+", t) + [t[i:i + 3] for i in range(max(0, len(t) - 2))]
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) == 0 else -1.0
        return v.tolist()

    async def embed(self, texts):
        return [self._vec(t) for t in texts]


class OpenAICompatEmbedder(Embedder):
    """Any `/embeddings` endpoint in the OpenAI format."""

    def __init__(self, model: str, *, base_url: str | None = None, api_key_env: str = "OPENAI_API_KEY"):
        self.model = model
        self.name = f"embed:{model}"
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key_env = api_key_env

    async def embed(self, texts):
        headers = {}
        if key := os.environ.get(self.api_key_env):
            headers["Authorization"] = f"Bearer {key}"
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(f"{self.base_url}/embeddings", headers=headers, json={"model": self.model, "input": list(texts)})
            resp.raise_for_status()
            return [d["embedding"] for d in sorted(resp.json()["data"], key=lambda d: d["index"])]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    a_, b_ = np.asarray(a, float), np.asarray(b, float)
    na, nb = np.linalg.norm(a_), np.linalg.norm(b_)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a_, b_) / (na * nb))


class EmbeddingSimilarity(Scorer):
    """Cosine similarity between output and expected, clipped to [0, 1].

    With `threshold`, the score is 1 if similarity >= threshold, else 0.
    """

    def __init__(self, embedder: Embedder | None = None, *, threshold: float | None = None, name: str = "similarity"):
        self.embedder = embedder or HashingEmbedder()
        self.threshold, self.name = threshold, name

    async def ascore(self, input, output, expected=None) -> Score:
        if expected is None:
            return Score(None, "no expected value")
        refs = expected if isinstance(expected, list) else [expected]
        vecs = await self.embedder.embed([str(output)] + [str(r) for r in refs])
        sim = max(cosine(vecs[0], r) for r in vecs[1:])
        sim = 0.0 if math.isnan(sim) else min(1.0, max(0.0, sim))
        if self.threshold is not None:
            return Score(1.0 if sim >= self.threshold else 0.0, f"similarity {sim:.3f} vs threshold {self.threshold}", {"similarity": sim})
        return Score(sim, f"cosine similarity {sim:.3f}", {"similarity": sim})
