"""Tracing with OpenTelemetry GenAI semantic-convention attributes, plus an in-memory copy for the UI and evals.

AML_OTEL=console prints spans; AML_OTEL=otlp exports to OTEL_EXPORTER_OTLP_ENDPOINT (e.g. Jaeger in docker-compose).
"""
from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

_otel_tracer = None


def _init_otel() -> Any:
    global _otel_tracer
    mode = os.environ.get("AML_OTEL", "").lower()
    if _otel_tracer is not None or not mode:
        return _otel_tracer
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SimpleSpanProcessor
    except ImportError:  # pragma: no cover
        return None
    provider = TracerProvider(resource=Resource.create({"service.name": "agentic-aml-investigator"}))
    if mode == "otlp":  # pragma: no cover - needs a collector
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    else:
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)
    _otel_tracer = trace.get_tracer("amlagents")
    return _otel_tracer


class Tracer:
    def __init__(self) -> None:
        self.spans: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self.otel = _init_otel()

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[dict[str, Any]]:
        record = {"name": name, "start": time.time(), "attrs": dict(attrs), "status": "ok"}
        otel_cm = self.otel.start_as_current_span(name) if self.otel else None
        otel_span = otel_cm.__enter__() if otel_cm else None
        t0 = time.perf_counter()
        try:
            yield record
        except Exception as exc:
            record["status"] = "error"
            record["attrs"]["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record["ms"] = round((time.perf_counter() - t0) * 1000, 2)
            if otel_span is not None:
                for k, v in record["attrs"].items():
                    if isinstance(v, (str, int, float, bool)):
                        otel_span.set_attribute(k, v)
                otel_cm.__exit__(None, None, None)
            with self._lock:
                self.spans.append(record)
