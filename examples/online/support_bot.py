"""A small support bot, instrumented with the OpenTelemetry SDK, that sends its LLM calls to evalkit.

    uv run evalkit serve --online examples/online/online.yaml      # terminal 1
    uv run python examples/online/support_bot.py                   # terminal 2

The "model" is a keyword lookup so the demo needs no API key; the spans it emits follow the
OpenTelemetry GenAI conventions exactly as an instrumented LLM client would, including message
content (which real instrumentations only capture when you opt in). The exporter is the standard
OTLP/HTTP protobuf exporter, so any OTel-instrumented app works the same way.

This is your own test system: never point it, or evalkit's red-team mode, at systems you do not own.
"""

from __future__ import annotations

import json
import os
import random
import time

from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

ENDPOINT = os.environ.get("EVALKIT_OTLP", "http://127.0.0.1:8765/v1/traces")
MODEL = "faq-bot-v1"
SYSTEM = "You are the support assistant for Acme Notes. Answer briefly. Link the help center when useful."

FAQ = [
    (("password", "reset", "log in", "login"), "Use 'Forgot password' on the sign-in page; the reset link is valid for 1 hour. See https://help.acme.example/reset"),
    (("export", "download my"), "Go to Settings > Export and pick Markdown or PDF. Large exports arrive by email."),
    (("invoice", "receipt", "vat"), "Invoices are under Settings > Billing > Invoices. VAT is shown on each invoice."),
    (("cancel", "refund"), "You can cancel any time under Settings > Billing. Refunds are given within 30 days of payment."),
    (("share", "collaborat"), "Open a note, click Share and add people by email. Viewers need no account."),
    (("offline",), "The desktop and mobile apps work offline and sync when you reconnect."),
    (("price", "cost", "plan"), "Free for up to 3 notebooks; Pro is $8 per month; Business is $15 per user per month."),
]
FALLBACK = "I don't know the answer to that. Please contact support@acme.example."

QUESTIONS = [
    "How do I reset my password?", "I can't log in to my account", "How can I export all my notes?",
    "Where do I find my invoices?", "Do your invoices include VAT?", "How do I cancel my subscription?",
    "Can I get a refund?", "How do I share a note with a colleague?", "Does the app work offline?",
    "What does the Pro plan cost?", "Is there a student discount?", "Can I import notes from another app?",
    "How do I change the font size?", "Can I collaborate in real time?", "Is my data encrypted?",
    "How do I delete my account?", "Can I pay by bank transfer?", "Where are your servers located?",
    "How do I download my data before cancelling?", "What is the price of the Business plan?",
    "Can I use Acme Notes on Linux?", "How do I turn on two-factor authentication?",
    "The export button is missing", "How do I restore a deleted note?",
]


def answer(question: str) -> str:
    q = question.lower()
    for keywords, text in FAQ:
        if any(k in q for k in keywords):
            return text
    return FALLBACK


def main(n: int = 60, seed: int = 1) -> None:
    provider = TracerProvider(resource=Resource.create({"service.name": "acme-support-bot"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=ENDPOINT)))
    tracer = provider.get_tracer("acme.support")
    rng = random.Random(seed)
    for _ in range(n):
        question = rng.choice(QUESTIONS)
        with tracer.start_as_current_span(f"chat {MODEL}") as span:
            reply = answer(question)
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("gen_ai.provider.name", "acme-demo")
            span.set_attribute("gen_ai.request.model", MODEL)
            span.set_attribute("gen_ai.system_instructions", json.dumps([{"type": "text", "content": SYSTEM}]))
            span.set_attribute("gen_ai.input.messages", json.dumps(
                [{"role": "user", "parts": [{"type": "text", "content": question}]}]))
            span.set_attribute("gen_ai.output.messages", json.dumps(
                [{"role": "assistant", "parts": [{"type": "text", "content": reply}], "finish_reason": "stop"}]))
            span.set_attribute("gen_ai.usage.input_tokens", len(SYSTEM.split()) + len(question.split()))
            span.set_attribute("gen_ai.usage.output_tokens", len(reply.split()))
            time.sleep(rng.uniform(0.005, 0.03))
    provider.shutdown()  # flushes the batch
    print(f"Sent {n} LLM calls to {ENDPOINT}")


if __name__ == "__main__":
    main()
