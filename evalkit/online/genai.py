"""Turn spans into LLM calls using the OpenTelemetry GenAI semantic conventions.

Current conventions (now maintained in open-telemetry/semantic-conventions-genai) put the
conversation on the span as JSON: `gen_ai.input.messages`, `gen_ai.output.messages` and
`gen_ai.system_instructions`, each a list of messages/parts such as
`[{"role": "user", "parts": [{"type": "text", "content": "..."}]}]`. Content capture is opt-in
in most instrumentations (e.g. OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true), so a
span without it is kept but cannot be scored.

Older shapes are still common and are read too:
- `gen_ai.prompt` / `gen_ai.completion` as plain attributes, or on span events
  `gen_ai.content.prompt` / `gen_ai.content.completion`;
- indexed attributes `gen_ai.prompt.{i}.role|content` and `gen_ai.completion.{i}.content` (OpenLLMetry).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from evalkit.online.otlp import Span


@dataclass
class LLMCall:
    trace_id: str
    span_id: str
    name: str
    service: str | None
    model: str | None
    operation: str | None
    messages: list[dict[str, Any]]          # normalized input: [{"role", "content"}]
    output: str | None
    system: str | None = None
    duration_ms: float | None = None
    start_ns: int = 0
    usage: dict[str, int] = field(default_factory=dict)
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def has_content(self) -> bool:
        return bool(self.messages) and self.output is not None

    @property
    def user_text(self) -> str | None:
        for m in reversed(self.messages):
            if m["role"] == "user":
                return m["content"]
        return None

    def eval_input(self, context_attribute: str | None = None) -> Any:
        """What a scorer (and a dataset example) sees as `input`."""
        turns = [m for m in self.messages if m["role"] != "system"]
        base: Any = self.user_text if len(turns) <= 1 else {"messages": turns}
        if context_attribute and self.attributes.get(context_attribute) is not None:
            base = {"question": base, "context": self.attributes[context_attribute]}
        return base


def _maybe_json(v: Any) -> Any:
    if isinstance(v, str) and v.strip()[:1] in ("[", "{"):
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def _parts_text(parts: Any) -> str:
    if isinstance(parts, str):
        return parts
    out = []
    for p in parts or []:
        if isinstance(p, str):
            out.append(p)
        elif isinstance(p, dict):
            if p.get("type", "text") == "text" and "content" in p:
                out.append(str(p["content"]))
            elif "text" in p:
                out.append(str(p["text"]))
    return "".join(out)


def _messages(raw: Any) -> list[dict[str, Any]]:
    raw = _maybe_json(raw)
    if isinstance(raw, str):
        return [{"role": "user", "content": raw}]
    msgs = []
    for m in raw or []:
        if not isinstance(m, dict):
            continue
        content = _parts_text(m["parts"]) if "parts" in m else _parts_text(m.get("content"))
        msgs.append({"role": m.get("role", "user"), "content": content})
    return msgs


_INDEXED = re.compile(r"^gen_ai\.(prompt|completion)\.(\d+)\.(role|content)$")


def _indexed(attrs: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    found: dict[int, dict[str, Any]] = {}
    for k, v in attrs.items():
        m = _INDEXED.match(k)
        if m and m.group(1) == kind:
            found.setdefault(int(m.group(2)), {})[m.group(3)] = v
    return [{"role": d.get("role", "user" if kind == "prompt" else "assistant"), "content": str(d.get("content", ""))}
            for _, d in sorted(found.items())]


def extract_llm_call(span: Span) -> LLMCall | None:
    a = span.attributes
    if not any(k.startswith("gen_ai.") for k in a) and not any(n.startswith("gen_ai.") for n, _ in span.events):
        return None
    events = {name: attrs for name, attrs in span.events}

    if "gen_ai.input.messages" in a:
        messages = _messages(a["gen_ai.input.messages"])
    elif "gen_ai.prompt" in a:
        messages = _messages(a["gen_ai.prompt"])
    elif "gen_ai.content.prompt" in events:
        messages = _messages(events["gen_ai.content.prompt"].get("gen_ai.prompt"))
    else:
        messages = _indexed(a, "prompt")

    output: str | None = None
    if "gen_ai.output.messages" in a:
        out_msgs = _messages(a["gen_ai.output.messages"])
        output = "\n".join(m["content"] for m in out_msgs) if out_msgs else None
    elif "gen_ai.completion" in a:
        output = "\n".join(m["content"] for m in _messages(a["gen_ai.completion"]))
    elif "gen_ai.content.completion" in events:
        output = "\n".join(m["content"] for m in _messages(events["gen_ai.content.completion"].get("gen_ai.completion")))
    else:
        comp = _indexed(a, "completion")
        output = "\n".join(m["content"] for m in comp) if comp else None

    system = a.get("gen_ai.system_instructions")
    system = _parts_text(_maybe_json(system)) if system is not None else None
    if system is None:
        sys_msgs = [m["content"] for m in messages if m["role"] == "system"]
        system = "\n".join(sys_msgs) or None

    usage = {k.removeprefix("gen_ai.usage."): int(v) for k, v in a.items()
             if k.startswith("gen_ai.usage.") and isinstance(v, (int, float))}
    return LLMCall(
        trace_id=span.trace_id, span_id=span.span_id, name=span.name, service=span.service,
        model=a.get("gen_ai.response.model") or a.get("gen_ai.request.model"),
        operation=a.get("gen_ai.operation.name"),
        messages=messages, output=output, system=system,
        duration_ms=span.duration_ms, start_ns=span.start_ns, usage=usage, attributes=a,
    )


def extract_llm_calls(spans: list[Span]) -> list[LLMCall]:
    return [c for c in (extract_llm_call(s) for s in spans) if c is not None]
