"""Build targets, datasets and scorers from a YAML config."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from evalkit.core.dataset import Dataset
from evalkit.core.runner import RunnerConfig
from evalkit.core.target import FunctionTarget, HTTPTarget, PromptTarget, Target


def import_object(ref: str, base_dir: Path) -> Any:
    """Import `path/to/file.py:attr` (relative to base_dir) or `package.module:attr`."""
    if ":" not in ref:
        raise ValueError(f"Expected 'module:attr' or 'file.py:attr', got {ref!r}")
    mod_ref, attr = ref.rsplit(":", 1)
    if mod_ref.endswith(".py"):
        file = (base_dir / mod_ref).resolve()
        mod_name = f"_evalkit_user_{file.stem}_{abs(hash(str(file)))}"
        if mod_name in sys.modules:
            module = sys.modules[mod_name]
        else:
            spec = importlib.util.spec_from_file_location(mod_name, file)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot import {file}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = module
            sys.path.insert(0, str(file.parent))
            try:
                spec.loader.exec_module(module)
            finally:
                sys.path.remove(str(file.parent))
    else:
        module = importlib.import_module(mod_ref)
    obj = module
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def build_target(spec: dict[str, Any], base_dir: Path) -> Target:
    kind = spec.get("type", "python")
    if kind == "python":
        fn = import_object(spec["function"], base_dir)
        return FunctionTarget(fn, name=spec.get("name"), version=spec.get("version"))
    if kind == "http":
        return HTTPTarget(spec["url"], method=spec.get("method", "POST"), headers=spec.get("headers"), body=spec.get("body"),
                          response_path=spec.get("response_path"), name=spec.get("name"), version=spec.get("version"))
    if kind == "prompt":
        from evalkit.llm import build_client

        template = spec.get("template")
        if template is None and "template_file" in spec:
            template = (base_dir / spec["template_file"]).read_text(encoding="utf-8")
        if template is None:
            raise ValueError("prompt target needs 'template' or 'template_file'")
        return PromptTarget(template, build_client(spec.get("provider", "anthropic"), spec.get("client") or {}), spec["model"],
                            system=spec.get("system"), params=spec.get("params"), name=spec.get("name"))
    raise ValueError(f"Unknown target type {kind!r}")


@dataclass
class EvalConfig:
    name: str | None
    experiment: str | None
    target: Target
    dataset: Dataset
    scorers: list
    runner: RunnerConfig
    db: str | None
    raw: dict[str, Any] = field(default_factory=dict)
    base_dir: Path = Path(".")
    regression: dict[str, Any] = field(default_factory=dict)


def load_config(path: str | Path) -> EvalConfig:
    from evalkit.scorers import build_scorer

    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = path.parent
    ds_spec = raw["dataset"]
    if isinstance(ds_spec, str):
        ds_spec = {"path": ds_spec}
    dataset = Dataset.from_jsonl(base / ds_spec["path"], name=ds_spec.get("name"))
    runner_cfg = RunnerConfig(**(raw.get("runner") or {}))
    db = raw.get("db")
    if db:
        db = str(base / db)
    return EvalConfig(
        name=raw.get("name"),
        experiment=raw.get("experiment"),
        target=build_target(raw["target"], base),
        dataset=dataset,
        scorers=[build_scorer(s, base) for s in raw.get("scorers") or [{"type": "exact"}]],
        runner=runner_cfg,
        db=db,
        raw=raw,
        base_dir=base,
        regression=raw.get("regression") or {},
    )
