"""
What the API tells you about itself:

- Request IDs: every request gets one, the caller's X-Request-ID if it sent a sensible one, otherwise a new one.
  It goes back in the X-Request-ID header and into the log line and the error body, so they can be matched up.
- Logs: one JSON line per request (method, route, status, duration, model version, request ID), which a log system
  can search and count. Health checks and metric scrapes, which come every few seconds, are left out.
- Metrics: Prometheus counters and histograms at /metrics, for dashboards and alerts.
"""
import json
import logging
import re
import sys
import time
import uuid
from datetime import UTC, datetime

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from starlette.datastructures import Headers, MutableHeaders

REQUEST_ID_HEADER = "X-Request-ID"
# An ID sent by the caller is kept only if it looks like an ID: short, and letters, digits, dots, dashes, underscores.
# Anything else (very long, spaces, line breaks that could fake log lines) is replaced with a new ID.
SAFE_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
QUIET_PATHS = {"/health", "/ready", "/metrics"}

access_log = logging.getLogger("penguin_api.access")


def request_id_of(request):
    return getattr(request.state, "request_id", "-")


class JsonFormatter(logging.Formatter):
    """One JSON object per log line. The request's details are added as fields when they are given."""
    FIELDS = ("request_id", "method", "path", "route", "status", "duration_ms", "model_version")

    def format(self, record):
        line = {"time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
                "level": record.levelname.lower(), "logger": record.name, "message": record.getMessage()}
        line.update({field: getattr(record, field) for field in self.FIELDS if hasattr(record, field)})
        if record.exc_info:
            line["error"] = self.formatException(record.exc_info)
        return json.dumps(line)


def configure_logging(level):
    """Sends the API's logs, uvicorn's and Python's warnings to standard output as JSON lines."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logging.captureWarnings(True)
    for name in ("penguin_api", "uvicorn", "uvicorn.error", "py.warnings"):
        logger = logging.getLogger(name)
        logger.handlers = [handler]
        logger.setLevel(level.upper())
        logger.propagate = False


class Metrics:
    """The API's Prometheus metrics, in a registry of their own (so tests can create several apps)."""

    def __init__(self):
        self.registry = CollectorRegistry()
        self.requests = Counter("http_requests_total", "HTTP requests answered, by method, route and status",
                                ["method", "route", "status"], registry=self.registry)
        self.duration = Histogram("http_request_duration_seconds", "Time to answer a request, by route", ["route"],
                                  buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
                                  registry=self.registry)
        self.in_progress = Gauge("http_requests_in_progress", "Requests being answered right now",
                                 registry=self.registry)
        self.predictions = Counter("penguin_predictions_total", "Penguins predicted, by predicted species",
                                   ["species"], registry=self.registry)
        self.input_warnings = Counter("penguin_input_warnings_total",
                                      "Warnings about inputs, by field and kind (out_of_range or missing)",
                                      ["field", "kind"], registry=self.registry)
        self.batch_size = Histogram("penguin_batch_size", "Penguins per call to the model, by batcher", ["batcher"],
                                    buckets=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000), registry=self.registry)
        self.model_info = Gauge("penguin_model_info", "The model being served (1), by version", ["version"],
                                registry=self.registry)
        self.model_load_seconds = Gauge("penguin_model_load_seconds",
                                        "How long loading the model took when the API started",
                                        registry=self.registry)

    def render(self):
        return generate_latest(self.registry)


class ObservabilityMiddleware:
    """
    For every request: gives it an ID, times it, counts it in the metrics and writes its log line.
    A plain ASGI middleware: Starlette's BaseHTTPMiddleware is simpler to write but slower.
    """

    def __init__(self, app, metrics):
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        sent = Headers(scope=scope).get(REQUEST_ID_HEADER, "")
        request_id = sent if SAFE_ID.fullmatch(sent) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        response = {"status": 500, "model_version": None}  # 500 unless a response starts: the app crashed

        async def send_with_id(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers[REQUEST_ID_HEADER] = request_id
                response.update(status=message["status"], model_version=headers.get("x-model-version"))
            await send(message)

        start = time.perf_counter()
        self.metrics.in_progress.inc()
        try:
            await self.app(scope, receive, send_with_id)
        finally:
            self.metrics.in_progress.dec()
            duration = time.perf_counter() - start
            # The route's pattern (e.g. /v1/predict), never the raw path, which could be anything a caller sends
            route = getattr(scope.get("route"), "path", "unmatched")
            self.metrics.requests.labels(scope["method"], route, str(response["status"])).inc()
            self.metrics.duration.labels(route).observe(duration)
            if scope["path"] not in QUIET_PATHS:
                access_log.info("%s %s %d %.1f ms", scope["method"], scope["path"], response["status"],
                                duration * 1000,
                                extra={"request_id": request_id, "method": scope["method"], "path": scope["path"],
                                       "route": route, "status": response["status"],
                                       "duration_ms": round(duration * 1000, 2),
                                       "model_version": response["model_version"]})
