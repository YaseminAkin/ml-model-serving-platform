"""Structured logging shared by the gateway and the background workers.

Everything is routed through structlog, including stdlib loggers such as
uvicorn and SQLAlchemy, so every line has the same shape: one JSON object
per line in production (LOG_FORMAT=json), a readable coloured line in
development (LOG_FORMAT=pretty). Fields bound with
structlog.contextvars (request_id, model_version, ...) are merged into
every line logged while handling that request.
"""

import logging
import os
import sys

import structlog
from dotenv import load_dotenv

load_dotenv()


def configure_logging() -> None:
    """Configure structlog and the stdlib root logger from LOG_LEVEL/LOG_FORMAT."""
    level = os.environ.get("LOG_LEVEL", "INFO").upper()
    log_format = os.environ.get("LOG_FORMAT", "pretty").lower()

    shared_processors: list[structlog.typing.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
    ]

    renderer: list[structlog.typing.Processor]
    if log_format == "json":
        renderer = [
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ]
    else:
        renderer = [structlog.dev.ConsoleRenderer()]

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared_processors,
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                *renderer,
            ],
        )
    )
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)

    # uvicorn installs its own plain-text handlers; send its records through
    # the root handler instead. Its access log is silenced because the
    # gateway's request middleware already logs every request, with more
    # fields.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers = []
        uvicorn_logger.propagate = True
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
