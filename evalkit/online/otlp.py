"""Decode OTLP/HTTP trace exports (JSON always, protobuf when `opentelemetry-proto` is installed).

Only what online eval needs is kept: ids, name, service, times, attributes and span events.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Span:
    trace_id: str
    span_id: str
    name: str
    service: str | None = None
    parent_span_id: str | None = None
    start_ns: int = 0
    end_ns: int = 0
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    @property
    def duration_ms(self) -> float | None:
        return (self.end_ns - self.start_ns) / 1e6 if self.end_ns and self.start_ns else None


class OTLPDecodeError(ValueError):
    pass


# ---- JSON encoding (https://opentelemetry.io/docs/specs/otlp/#json-protobuf-encoding) -------------


def _any_value(v: dict[str, Any] | None) -> Any:
    if not v:
        return None
    if "stringValue" in v:
        return v["stringValue"]
    if "boolValue" in v:
        return bool(v["boolValue"])
    if "intValue" in v:
        return int(v["intValue"])  # 64-bit ints are strings in OTLP JSON
    if "doubleValue" in v:
        return float(v["doubleValue"])
    if "arrayValue" in v:
        return [_any_value(x) for x in v["arrayValue"].get("values", [])]
    if "kvlistValue" in v:
        return _attrs(v["kvlistValue"].get("values", []))
    if "bytesValue" in v:
        return v["bytesValue"]
    return None


def _attrs(kvs: list[dict[str, Any]] | None) -> dict[str, Any]:
    return {kv["key"]: _any_value(kv.get("value")) for kv in kvs or [] if "key" in kv}


def _parse_json(doc: dict[str, Any]) -> list[Span]:
    spans = []
    for rs in doc.get("resourceSpans", []):
        service = _attrs(rs.get("resource", {}).get("attributes")).get("service.name")
        for ss in rs.get("scopeSpans", []):
            for s in ss.get("spans", []):
                spans.append(Span(
                    trace_id=(s.get("traceId") or "").lower(), span_id=(s.get("spanId") or "").lower(),
                    parent_span_id=(s.get("parentSpanId") or "").lower() or None,
                    name=s.get("name", ""), service=service,
                    start_ns=int(s.get("startTimeUnixNano") or 0), end_ns=int(s.get("endTimeUnixNano") or 0),
                    attributes=_attrs(s.get("attributes")),
                    events=[(e.get("name", ""), _attrs(e.get("attributes"))) for e in s.get("events", [])],
                ))
    return spans


# ---- protobuf encoding --------------------------------------------------------------------------


def _pb_value(v) -> Any:
    kind = v.WhichOneof("value")
    if kind is None:
        return None
    if kind == "array_value":
        return [_pb_value(x) for x in v.array_value.values]
    if kind == "kvlist_value":
        return {kv.key: _pb_value(kv.value) for kv in v.kvlist_value.values}
    return getattr(v, kind)


def _parse_protobuf(body: bytes) -> list[Span]:
    try:
        from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise OTLPDecodeError("protobuf OTLP needs `pip install \"evalkit-ci[otel]\"`; or export with "
                              "OTEL_EXPORTER_OTLP_PROTOCOL=http/json") from e
    req = ExportTraceServiceRequest()
    try:
        req.ParseFromString(body)
    except Exception as e:
        raise OTLPDecodeError(f"invalid OTLP protobuf: {e}") from e
    spans = []
    for rs in req.resource_spans:
        service = {kv.key: _pb_value(kv.value) for kv in rs.resource.attributes}.get("service.name")
        for ss in rs.scope_spans:
            for s in ss.spans:
                spans.append(Span(
                    trace_id=s.trace_id.hex(), span_id=s.span_id.hex(), parent_span_id=s.parent_span_id.hex() or None,
                    name=s.name, service=service, start_ns=s.start_time_unix_nano, end_ns=s.end_time_unix_nano,
                    attributes={kv.key: _pb_value(kv.value) for kv in s.attributes},
                    events=[(e.name, {kv.key: _pb_value(kv.value) for kv in e.attributes}) for e in s.events],
                ))
    return spans


def parse_otlp(body: bytes, content_type: str = "application/json", content_encoding: str | None = None) -> list[Span]:
    """Decode an OTLP/HTTP `/v1/traces` request body."""
    if (content_encoding or "").lower() == "gzip":
        body = gzip.decompress(body)
    ct = (content_type or "").split(";")[0].strip().lower()
    if ct in ("application/x-protobuf", "application/protobuf"):
        return _parse_protobuf(body)
    try:
        doc = json.loads(body or b"{}")
    except ValueError as e:
        raise OTLPDecodeError(f"invalid OTLP JSON: {e}") from e
    if not isinstance(doc, dict):
        raise OTLPDecodeError("OTLP JSON must be an object with resourceSpans")
    return _parse_json(doc)
