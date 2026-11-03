"""Tests for structured logging: the request log line and JSON output."""

import json
import logging
import uuid
from contextlib import contextmanager

import structlog

from gateway.logging_config import configure_logging

API_KEY_HEADER = {"X-API-Key": "dev"}


def _request_logs(entries, path):
    return [e for e in entries if e["event"] == "request" and e["path"] == path]


def test_predict_request_is_logged_with_prediction_fields(client, log_entries):
    response = client.post(
        "/predict", json={"text": "great product"}, headers=API_KEY_HEADER
    )

    [entry] = _request_logs(log_entries, "/predict")
    assert entry["request_id"] == response.headers["X-Request-ID"]
    assert entry["method"] == "POST"
    assert entry["status_code"] == 200
    assert entry["model_version"] == "v1"
    assert entry["input_length"] == len("great product")
    assert entry["cache_hit"] is False
    assert entry["latency_ms"] > 0


def test_request_id_is_a_fresh_uuid4_by_default(client):
    first = client.get("/health").headers["X-Request-ID"]
    second = client.get("/health").headers["X-Request-ID"]

    assert uuid.UUID(first).version == 4
    assert first != second


def test_incoming_request_id_is_reused(client, log_entries):
    response = client.get("/health", headers={"X-Request-ID": "upstream-abc-123"})

    assert response.headers["X-Request-ID"] == "upstream-abc-123"
    assert _request_logs(log_entries, "/health")[0]["request_id"] == "upstream-abc-123"


def test_rejected_request_is_logged_with_its_status(client, log_entries):
    client.post("/predict", json={"text": "great product"})

    [entry] = _request_logs(log_entries, "/predict")
    assert entry["status_code"] == 401
    assert "model_version" not in entry


def test_request_context_does_not_leak_between_requests(client, log_entries):
    client.post("/predict", json={"text": "great product"}, headers=API_KEY_HEADER)
    client.get("/health")

    [health] = _request_logs(log_entries, "/health")
    assert "model_version" not in health


def test_health_and_metrics_requests_log_at_debug(client, log_entries):
    client.get("/health")
    client.get("/metrics")

    assert _request_logs(log_entries, "/health")[0]["log_level"] == "debug"
    assert _request_logs(log_entries, "/metrics")[0]["log_level"] == "debug"


@contextmanager
def _logging_configured(monkeypatch, **env):
    """Run configure_logging() with `env`, then restore the previous setup."""
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    saved_config = structlog.get_config()
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    configure_logging()
    try:
        yield
    finally:
        root.handlers, root.level = saved_handlers, saved_level
        structlog.configure(**saved_config)


def _json_lines(output):
    return [json.loads(line) for line in output.strip().splitlines()]


def test_json_format_renders_structlog_events_as_json(monkeypatch, capsys):
    with _logging_configured(monkeypatch, LOG_FORMAT="json", LOG_LEVEL="INFO"):
        structlog.contextvars.bind_contextvars(request_id="req-1")
        structlog.get_logger("test").info("hello", answer=42)
        structlog.contextvars.clear_contextvars()

    [entry] = _json_lines(capsys.readouterr().out)
    assert entry["event"] == "hello"
    assert entry["answer"] == 42
    assert entry["request_id"] == "req-1"
    assert entry["level"] == "info"
    assert "timestamp" in entry


def test_json_format_also_renders_stdlib_loggers(monkeypatch, capsys):
    with _logging_configured(monkeypatch, LOG_FORMAT="json", LOG_LEVEL="INFO"):
        logging.getLogger("uvicorn.error").info("server started")

    [entry] = _json_lines(capsys.readouterr().out)
    assert entry["event"] == "server started"
    assert entry["logger"] == "uvicorn.error"


def test_log_level_filters_lower_levels(monkeypatch, capsys):
    with _logging_configured(monkeypatch, LOG_FORMAT="json", LOG_LEVEL="WARNING"):
        structlog.get_logger("test").info("hidden")
        structlog.get_logger("test").warning("shown")

    assert [e["event"] for e in _json_lines(capsys.readouterr().out)] == ["shown"]
