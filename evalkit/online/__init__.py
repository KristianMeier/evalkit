"""Online evaluation: receive OpenTelemetry traces, score a sample, turn traces into test cases."""

from evalkit.online.genai import LLMCall, extract_llm_calls
from evalkit.online.otlp import Span, parse_otlp

__all__ = ["LLMCall", "Span", "extract_llm_calls", "parse_otlp"]
