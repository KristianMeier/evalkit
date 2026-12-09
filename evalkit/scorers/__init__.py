"""Scorers and the registry used by YAML configs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from evalkit.scorers.base import Score, Scorer, coerce_score
from evalkit.scorers.custom import FunctionScorer, scorer
from evalkit.scorers.exact import Contains, ExactMatch, NumericTolerance
from evalkit.scorers.json_schema import JSONSchema
from evalkit.scorers.llm_judge import Judge, LLMJudge, Rubric
from evalkit.scorers.pairwise import PairwiseJudge, PairwiseScorer
from evalkit.scorers.regex import Regex
from evalkit.scorers.similarity import EmbeddingSimilarity, HashingEmbedder, OpenAICompatEmbedder

_REGISTRY: dict[str, Callable[[dict[str, Any], Path], Scorer]] = {}


def register(type_name: str):
    def deco(builder):
        _REGISTRY[type_name] = builder
        return builder
    return deco


def _kwargs(spec: dict[str, Any], *drop: str) -> dict[str, Any]:
    return {k: v for k, v in spec.items() if k not in ("type", *drop)}


def _judges(spec: dict[str, Any]) -> list[Judge]:
    from evalkit.llm import build_client

    entries = spec.get("judges") or [{"provider": spec.get("provider", "anthropic"), "model": spec["model"], **({"client": spec["client"]} if "client" in spec else {})}]
    return [Judge(build_client(j.get("provider", "anthropic"), j.get("client")), j["model"], j.get("params") or {}) for j in entries]


register("exact")(lambda spec, base: ExactMatch(**_kwargs(spec)))
register("contains")(lambda spec, base: Contains(**_kwargs(spec)))
register("numeric")(lambda spec, base: NumericTolerance(**_kwargs(spec)))
register("regex")(lambda spec, base: Regex(**_kwargs(spec)))


@register("json_schema")
def _json_schema(spec, base):
    schema = spec["schema"]
    if isinstance(schema, str):
        schema = base / schema
    return JSONSchema(schema, name=spec.get("name", "json_schema"))


@register("similarity")
def _similarity(spec, base):
    emb = spec.get("embedder", "hashing")
    embedder = HashingEmbedder() if emb == "hashing" else OpenAICompatEmbedder(spec["model"], base_url=spec.get("base_url"))
    return EmbeddingSimilarity(embedder, threshold=spec.get("threshold"), name=spec.get("name", "similarity"))


@register("llm_judge")
def _llm_judge(spec, base):
    rubric = spec["rubric"]
    if isinstance(rubric, str):
        rubric = base / rubric
    return LLMJudge(rubric, _judges(spec), aggregation=spec.get("aggregation", "majority"), name=spec.get("name"))


@register("pairwise")
def _pairwise(spec, base):
    j = _judges(spec)[0]
    judge = PairwiseJudge(j.client, j.model, spec.get("criteria", "Which response is more helpful, correct and on point?"), **j.params)
    return PairwiseScorer(judge, name=spec.get("name", "pairwise"))


@register("custom")
def _custom(spec, base):
    from evalkit.core.config import import_object

    obj = import_object(spec["function"], base)
    if isinstance(obj, Scorer):
        return obj
    return FunctionScorer(obj, name=spec.get("name"))


def build_scorer(spec: dict[str, Any] | str, base_dir: Path) -> Scorer:
    if isinstance(spec, str):
        spec = {"type": spec}
    kind = spec.get("type")
    if kind not in _REGISTRY:
        raise ValueError(f"Unknown scorer type {kind!r}. Known: {sorted(_REGISTRY)}")
    return _REGISTRY[kind](spec, Path(base_dir))


__all__ = [
    "Score", "Scorer", "coerce_score", "scorer", "FunctionScorer",
    "ExactMatch", "Contains", "NumericTolerance", "Regex", "JSONSchema",
    "EmbeddingSimilarity", "HashingEmbedder", "OpenAICompatEmbedder",
    "LLMJudge", "Judge", "Rubric", "PairwiseJudge", "PairwiseScorer",
    "build_scorer", "register",
]
