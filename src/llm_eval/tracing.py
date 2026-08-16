"""OpenTelemetry tracing, plus a pluggable exporter seam.

What is verified: the OTel spans below are emitted on every run and were confirmed by
running the demo with ``--trace console`` and reading the exported spans. That is the
default and the only path exercised end-to-end.

What is NOT verified: the Langfuse exporter. It is implemented as a thin OTLP-over-HTTP
exporter aimed at Langfuse's OpenTelemetry endpoint, which is the documented way to send
OTel data there, but it has never been run against a live Langfuse instance from this
repo. It is wired behind ``--trace langfuse`` and clearly marked untested in the README.
Nothing in the harness's own results depends on it.
"""

from __future__ import annotations

import base64
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)

logger = logging.getLogger(__name__)

TRACER_NAME = "llm_eval"
_PROVIDER: TracerProvider | None = None


def configure_tracing(mode: str = "off", service_name: str = "llm-eval-harness") -> None:
    """Install a tracer provider.

    ``mode`` is one of:
      * ``off``      - no spans exported (spans are still created, just dropped)
      * ``console``  - spans printed as JSON to stdout (verified)
      * ``langfuse`` - OTLP/HTTP to a Langfuse endpoint (UNTESTED - see module docstring)
    """
    global _PROVIDER
    if mode == "off":
        return

    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)
    exporter = _build_exporter(mode)
    if exporter is None:
        return
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    _PROVIDER = provider
    logger.debug("tracing configured: mode=%s", mode)


def _build_exporter(mode: str) -> SpanExporter | None:
    if mode == "console":
        return ConsoleSpanExporter()
    if mode == "langfuse":
        return _build_langfuse_exporter()
    logger.warning("unknown trace mode %r; tracing disabled", mode)
    return None


def _build_langfuse_exporter() -> SpanExporter | None:
    """Build an OTLP/HTTP exporter pointed at Langfuse. UNTESTED - see module docstring.

    Requires ``LANGFUSE_PUBLIC_KEY`` and ``LANGFUSE_SECRET_KEY``; ``LANGFUSE_HOST``
    defaults to Langfuse Cloud's EU region.
    """
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
    if not public_key or not secret_key:
        logger.warning(
            "trace mode 'langfuse' needs LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY; "
            "tracing disabled"
        )
        return None
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # noqa: PLC0415
            OTLPSpanExporter,
        )
    except ImportError:
        logger.warning(
            "trace mode 'langfuse' needs the OTLP HTTP exporter: "
            "pip install opentelemetry-exporter-otlp-proto-http"
        )
        return None
    host = os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com").rstrip("/")
    token = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
    exporter: SpanExporter = OTLPSpanExporter(
        endpoint=f"{host}/api/public/otel/v1/traces",
        headers={"Authorization": f"Basic {token}"},
    )
    return exporter


def get_tracer() -> trace.Tracer:
    return trace.get_tracer(TRACER_NAME)


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[trace.Span]:
    """Start a span with attributes, recording exceptions on the way out."""
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as current:
        for key, value in attributes.items():
            if value is not None:
                current.set_attribute(key, value)
        try:
            yield current
        except Exception as exc:
            current.record_exception(exc)
            current.set_status(trace.Status(trace.StatusCode.ERROR, str(exc)))
            raise


def shutdown_tracing() -> None:
    """Flush and shut down the provider, if this module installed one."""
    global _PROVIDER
    if _PROVIDER is not None:
        _PROVIDER.shutdown()
        _PROVIDER = None
