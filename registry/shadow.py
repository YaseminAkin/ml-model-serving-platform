"""Shadow mode: mirror live predictions to a shadow model version.

The shadow call runs fire-and-forget via asyncio.create_task() so it never
adds latency to the caller's response, and it must never raise into the
request path — any failure is logged and swallowed.

Shadow traffic is also best-effort under load. Its inference is queued at a
lower priority than production, and once SHADOW_MAX_PENDING mirrors are in
flight new ones are dropped (and counted) rather than queued without bound.
"""

import asyncio
import os

import structlog

from db.models import Prediction
from db.session import SessionLocal
from gateway import metrics
from gateway.models.model import Priority, predict_async

logger = structlog.get_logger(__name__)


def is_shadow_enabled() -> bool:
    """Whether shadow mode is on, read fresh from env on every call."""
    return os.environ.get("SHADOW_ENABLED", "false").lower() == "true"


# asyncio only holds a weak reference to tasks created via create_task; keep
# a strong reference here so they aren't garbage-collected mid-flight.
_background_tasks: set = set()


def _max_pending() -> int:
    return int(os.environ.get("SHADOW_MAX_PENDING", "100"))


def schedule_shadow_prediction(
    text: str, input_hash: str, shadow_version: str, model_path: str
) -> None:
    """Fire off a shadow prediction in the background, unless already saturated."""
    if len(_background_tasks) >= _max_pending():
        metrics.shadow_dropped_total.inc()
        return
    task = asyncio.create_task(
        _run_shadow_prediction(text, input_hash, shadow_version, model_path)
    )
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


async def _run_shadow_prediction(
    text: str, input_hash: str, shadow_version: str, model_path: str
) -> None:
    """Run inference against the shadow model and log the result."""
    try:
        result = await predict_async(text, model_path, Priority.SHADOW)
        async with SessionLocal() as db:
            db.add(
                Prediction(
                    model_version=shadow_version,
                    input_hash=input_hash,
                    text=text,
                    output={"label": result["label"], "score": result["score"]},
                    latency_ms=result["latency_ms"],
                    cached=False,
                )
            )
            await db.commit()
    except Exception:
        logger.exception("shadow_prediction_failed", shadow_version=shadow_version)
