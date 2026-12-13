"""
OpenTelemetry setup and span helpers.

Tracing is off unless one of these is set, so the agent runs as before
without any telemetry configuration:

    OTEL_EXPORTER_OTLP_ENDPOINT   send spans over OTLP/HTTP (e.g. Honeycomb)
    OTEL_TRACES_CONSOLE=true      print spans to the terminal

The OTLP exporter reads the standard OTEL_EXPORTER_OTLP_* variables itself,
so nothing here is specific to one backend.

Question, query and document text are left off spans unless
OTEL_CAPTURE_CONTENT=true.
"""

import os

from opentelemetry import trace
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SimpleSpanProcessor

DEFAULT_SERVICE_NAME = "enterprise-knowledge-agent"
_configured = False


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def setup_tracing() -> bool:
    """Install the tracer provider once. Returns True if spans are exported."""
    global _configured
    if _configured:
        return True

    use_otlp = bool(
        os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
        or os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    )
    use_console = _flag("OTEL_TRACES_CONSOLE")
    if not (use_otlp or use_console):
        return False

    name = os.environ.get("OTEL_SERVICE_NAME", DEFAULT_SERVICE_NAME)
    provider = TracerProvider(resource=Resource.create({SERVICE_NAME: name}))
    if use_otlp:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    if use_console:
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

    trace.set_tracer_provider(provider)
    _configured = True
    return True


def capture_content(span, key: str, value: str) -> None:
    """Attach free text to a span only when the operator opted in."""
    if _flag("OTEL_CAPTURE_CONTENT"):
        span.set_attribute(key, value)


def record_llm_call(span, model: str, response) -> None:
    """Model and token usage, using the OpenTelemetry GenAI attribute names."""
    span.set_attribute("gen_ai.operation.name", "chat")
    span.set_attribute("gen_ai.provider.name", "openai")
    span.set_attribute("gen_ai.request.model", model)
    usage = getattr(response, "usage", None)
    if usage is not None:
        span.set_attribute("gen_ai.usage.input_tokens", usage.prompt_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", usage.completion_tokens)
