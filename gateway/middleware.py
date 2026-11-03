"""Request logging middleware: one structured log line per HTTP request."""

import time
import uuid

import structlog
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = structlog.get_logger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"

# Prometheus scrapes and health checks would otherwise drown out real traffic.
_QUIET_PATHS = {"/health", "/metrics"}

_MAX_REQUEST_ID_LENGTH = 128


def _incoming_request_id(scope: Scope) -> str | None:
    """Reuse a caller- or proxy-supplied request id, if it looks sane."""
    for name, value in scope["headers"]:
        if name == b"x-request-id":
            request_id = value.decode("latin-1")
            if 0 < len(request_id) <= _MAX_REQUEST_ID_LENGTH:
                return request_id
    return None


class RequestLoggingMiddleware:
    """Tag each request with a request_id and log it once the response is sent.

    This is a pure ASGI middleware rather than Starlette's BaseHTTPMiddleware
    on purpose. BaseHTTPMiddleware runs the endpoint in a child task, so
    fields the endpoint binds with structlog.contextvars (model_version,
    cache_hit, ...) would never make it back to the log line written here.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _incoming_request_id(scope) or str(uuid.uuid4())
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        status_code = 500
        start = time.perf_counter()

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                MutableHeaders(scope=message).append(REQUEST_ID_HEADER, request_id)
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            if status_code >= 500:
                log = logger.error
            elif scope["path"] in _QUIET_PATHS:
                log = logger.debug
            else:
                log = logger.info
            log(
                "request",
                method=scope["method"],
                path=scope["path"],
                status_code=status_code,
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
            )
            structlog.contextvars.clear_contextvars()
