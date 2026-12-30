"""FastAPI application entry point for the ML model serving gateway."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy.ext.asyncio import AsyncSession

from db.session import SessionLocal
from gateway import cache
from gateway.logging_config import configure_logging
from gateway.metrics import sync_active_model_version_gauge
from gateway.middleware import RequestLoggingMiddleware
from gateway.models.model import DEFAULT_MODEL_PATH, ModelLoadError, load_model
from gateway.routers import eval as eval_router
from gateway.routers import models, predict
from gateway.schemas import CacheMetricsResponse
from registry.registry import get_production_model_version, get_shadow_model_version

configure_logging()

logger = structlog.get_logger(__name__)


async def _preload_models(db: AsyncSession) -> None:
    """Load the live versions up front, so no request waits for weights.

    A failure is logged rather than fatal: the registry API has to stay up
    for someone to promote a version that works.
    """
    production = await get_production_model_version(db)
    shadow = await get_shadow_model_version(db)
    paths = [production.path if production else DEFAULT_MODEL_PATH]
    if shadow is not None:
        paths.append(shadow.path)
    for path in paths:
        try:
            await asyncio.to_thread(load_model, path)
        except ModelLoadError:
            logger.exception("model_preload_failed", path=path)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    async with SessionLocal() as db:
        await sync_active_model_version_gauge(db)
        await _preload_models(db)
    yield


app = FastAPI(title="ML Serving Gateway", version="0.1.0", lifespan=lifespan)

app.add_middleware(RequestLoggingMiddleware)

app.include_router(predict.router)
app.include_router(models.router)
app.include_router(eval_router.router)


@app.get("/health")
async def health() -> dict[str, str]:
    """Return service liveness status."""
    return {"status": "ok"}


@app.get("/metrics/cache", response_model=CacheMetricsResponse)
async def cache_metrics() -> dict:
    """Return prediction cache hit-rate metrics."""
    return await cache.get_cache_stats()


@app.get("/metrics")
async def prometheus_metrics() -> Response:
    """Expose metrics in Prometheus text exposition format for scraping."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
