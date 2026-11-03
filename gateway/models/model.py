"""Sentiment analysis inference using a HuggingFace pipeline."""

import asyncio
import enum
import itertools
import queue
import threading
import time
from concurrent.futures import Future

from transformers import pipeline

_MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

_classifier = pipeline("text-classification", model=_MODEL_NAME)


class Priority(enum.IntEnum):
    """Inference queue priority. Lower values are served first."""

    PRODUCTION = 0
    SHADOW = 1


def predict(text: str) -> dict:
    """Run sentiment analysis on `text` and return label, score, and latency."""
    start = time.perf_counter()
    result = _classifier(text)[0]
    latency_ms = (time.perf_counter() - start) * 1000

    return {
        "label": result["label"],
        "score": result["score"],
        "latency_ms": latency_ms,
    }


class _InferenceWorker:
    """A single inference thread fed by a priority queue.

    Inference is CPU-bound, so it runs here rather than on the event loop,
    where it would stall every other request for the length of each forward
    pass. One thread also serialises calls into the pipeline: HuggingFace
    fast tokenizers aren't safe to call concurrently, and PyTorch already
    spreads each forward pass across cores.

    The priority queue is what keeps shadow mode from hurting production. A
    production call never waits behind queued shadow work, only behind the
    single call already running.
    """

    def __init__(self) -> None:
        self._queue: queue.PriorityQueue = queue.PriorityQueue()
        # Tie-breaker so equal-priority jobs run in arrival order.
        self._sequence = itertools.count()
        threading.Thread(target=self._run, name="inference", daemon=True).start()

    def submit(self, text: str, priority: Priority) -> Future:
        future: Future = Future()
        self._queue.put((priority, next(self._sequence), text, future))
        return future

    def _run(self) -> None:
        while True:
            _, _, text, future = self._queue.get()
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(predict(text))
            except Exception as exc:
                future.set_exception(exc)


_inference_worker = _InferenceWorker()


async def predict_async(text: str, priority: Priority = Priority.PRODUCTION) -> dict:
    """`predict`, run on the inference thread so the event loop stays free."""
    return await asyncio.wrap_future(_inference_worker.submit(text, priority))
