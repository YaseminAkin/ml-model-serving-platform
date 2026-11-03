"""Async eval worker — polls predictions and writes confidence/LLM-judge scores.

Runs as a separate process from the gateway so eval never sits on the
inference critical path, and can be re-run retroactively over old
predictions since scoring reads from the DB rather than the live request.
"""

import asyncio
import os

import structlog
from dotenv import load_dotenv
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from db.models import EvalResult, Prediction
from db.session import SessionLocal
from eval.scorer import (
    CONFIDENCE_METHOD,
    LLM_JUDGE_METHOD,
    score_confidence,
    score_llm_judge,
)
from gateway.logging_config import configure_logging

# Named explicitly: run via `python -m`, __name__ would be "__main__".
logger = structlog.get_logger("eval.worker")

load_dotenv()

POLL_INTERVAL_SECONDS = float(os.environ.get("EVAL_POLL_INTERVAL_SECONDS", "5"))
BATCH_SIZE = int(os.environ.get("EVAL_BATCH_SIZE", "20"))


async def _unscored_predictions(db: AsyncSession) -> list[Prediction]:
    """Predictions with no eval_results row at all yet."""
    result = await db.execute(
        select(Prediction)
        .outerjoin(EvalResult, EvalResult.prediction_id == Prediction.id)
        .where(EvalResult.id.is_(None))
        .order_by(Prediction.id)
        .limit(BATCH_SIZE)
    )
    return list(result.scalars().all())


async def _score_prediction(db: AsyncSession, prediction: Prediction) -> None:
    """Write confidence (always) and LLM-judge (if configured) eval scores."""
    db.add(
        EvalResult(
            prediction_id=prediction.id,
            score=score_confidence(prediction),
            method=CONFIDENCE_METHOD,
        )
    )

    llm_score = await score_llm_judge(prediction)
    if llm_score is not None:
        db.add(
            EvalResult(
                prediction_id=prediction.id,
                score=llm_score,
                method=LLM_JUDGE_METHOD,
            )
        )

    await db.commit()


async def run_once(db: AsyncSession) -> int:
    """Score one batch of unscored predictions. Returns how many were scored."""
    predictions = await _unscored_predictions(db)
    for prediction in predictions:
        await _score_prediction(db, prediction)
    return len(predictions)


async def _poll() -> int:
    """Score one batch in a fresh session. Returns 0 if the poll failed."""
    try:
        async with SessionLocal() as db:
            scored = await run_once(db)
    except Exception:
        logger.exception("eval_worker_poll_failed")
        return 0
    if scored:
        logger.info("predictions_scored", count=scored)
    return scored


async def run_forever() -> None:
    """Poll indefinitely, scoring new predictions as they appear."""
    logger.info(
        "eval_worker_starting",
        poll_interval_seconds=POLL_INTERVAL_SECONDS,
        batch_size=BATCH_SIZE,
    )
    while True:
        # A full batch means there's a backlog, so go straight back for more
        # rather than capping throughput at BATCH_SIZE per poll interval.
        if await _poll() < BATCH_SIZE:
            await asyncio.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    configure_logging()
    asyncio.run(run_forever())
