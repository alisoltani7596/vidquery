"""Structured JSON logs (Cloud Logging format), Prometheus metrics and OpenTelemetry traces."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

PROCESS_START = time.time()


class JsonFormatter(logging.Formatter):
    """One JSON object per line with Cloud Logging's special fields (severity, message, trace)."""

    def __init__(self, project: str | None = None) -> None:
        super().__init__()
        self.project = project

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "severity": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S") + f".{int(record.msecs):03d}Z",
        }
        fields = getattr(record, "json_fields", None)
        if isinstance(fields, dict):
            entry.update(fields)
        trace_id = _current_trace_id()
        if trace_id and self.project:
            entry["logging.googleapis.com/trace"] = f"projects/{self.project}/traces/{trace_id}"
        if record.exc_info:
            entry["stack_trace"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def _current_trace_id() -> str | None:
    try:
        from opentelemetry import trace

        ctx = trace.get_current_span().get_span_context()
        return format(ctx.trace_id, "032x") if ctx.is_valid else None
    except Exception:  # pragma: no cover - tracing is optional
        return None


def setup_logging(json_logs: bool, level: int = logging.INFO) -> None:
    root = logging.getLogger()
    root.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    project = os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("GCP_PROJECT")
    handler.setFormatter(
        JsonFormatter(project)
        if json_logs
        else logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root.addHandler(handler)
    root.setLevel(level)
    for noisy in ("uvicorn.access", "httpx", "httpcore", "urllib3", "google"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def setup_tracing(exporter: str, service_name: str) -> Any:
    """Return a tracer. ``gcp`` exports to Cloud Trace, ``console`` prints spans, ``none`` is a
    no-op tracer (OpenTelemetry's default)."""
    from opentelemetry import trace

    if exporter == "none":
        return trace.get_tracer("vidquery")
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if exporter == "gcp":
        from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter

        span_exporter: Any = CloudTraceSpanExporter()
    else:
        span_exporter = ConsoleSpanExporter()
    provider.add_span_processor(BatchSpanProcessor(span_exporter))
    trace.set_tracer_provider(provider)
    return trace.get_tracer("vidquery")


class Metrics:
    """Prometheus metrics (served at /metrics). Cloud Monitoring gets the same numbers from
    Cloud Run's built-in request metrics and log-based metrics on the JSON request logs."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.latency = Histogram(
            "vq_http_request_duration_seconds",
            "Request latency",
            ["route", "method", "status"],
            buckets=(0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 2, 5, 10, 30, 60, 120),
            registry=self.registry,
        )
        self.requests = Counter(
            "vq_http_requests_total",
            "Requests",
            ["route", "method", "status"],
            registry=self.registry,
        )
        self.errors = Counter(
            "vq_http_errors_total", "5xx responses", ["route"], registry=self.registry
        )
        self.rate_limited = Counter(
            "vq_rate_limited_total", "429 responses", ["route"], registry=self.registry
        )
        self.agent_steps = Histogram(
            "vq_agent_steps",
            "Agent steps per question",
            buckets=(1, 2, 3, 4, 5, 6, 7),
            registry=self.registry,
        )
        self.llm_cold_starts = Counter(
            "vq_llm_cold_starts_total",
            "LLM calls that hit a cold (scaled-to-zero) instance",
            registry=self.registry,
        )
        self.llm_tokens = Counter(
            "vq_llm_tokens_total", "LLM tokens", ["kind"], registry=self.registry
        )
        self.startup = Gauge(
            "vq_startup_seconds", "Startup phase durations", ["phase"], registry=self.registry
        )
