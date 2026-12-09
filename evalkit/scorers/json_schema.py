"""JSON-schema scorer: is the output valid JSON that matches a schema?"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from evalkit.scorers.base import Score, Scorer

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def parse_json_output(output: Any) -> Any:
    """Accept dicts/lists as-is; parse strings, tolerating a ```json fence around them."""
    if not isinstance(output, str):
        return output
    text = output.strip()
    if m := _FENCE.match(text):
        text = m.group(1)
    return json.loads(text)


class JSONSchema(Scorer):
    def __init__(self, schema: dict | str | Path, *, name: str = "json_schema"):
        if isinstance(schema, (str, Path)):
            schema = json.loads(Path(schema).read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        self.validator = Draft202012Validator(schema)
        self.name = name

    def score(self, input, output, expected=None) -> Score:
        try:
            data = parse_json_output(output)
        except (json.JSONDecodeError, TypeError) as e:
            return Score(0.0, f"not valid JSON: {e}")
        errors = sorted(self.validator.iter_errors(data), key=lambda e: list(e.path))
        if not errors:
            return Score(1.0, "valid")
        first = errors[0]
        where = "/".join(str(p) for p in first.path) or "(root)"
        return Score(0.0, f"{len(errors)} schema error(s); {where}: {first.message}")
