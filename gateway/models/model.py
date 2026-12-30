"""Sentiment analysis inference using HuggingFace pipelines, one per model path."""

import asyncio
import enum
import itertools
import queue
import threading
import time
from concurrent.futures import Future

from transformers import pipeline

# Served as "v1" until a version is promoted in the registry.
DEFAULT_MODEL_PATH = "distilbert-base-uncased-finetuned-sst-2-english"


class ModelLoadError(Exception):
    """Raised when a version's weights can't be loaded from its path."""


# Loaded pipelines by path. Two versions with the same path share one copy.
_classifiers: dict = {}
_load_lock = threading.Lock()


def load_model(path: str):
    """Return the pipeline for `path`, loading it on first use.

    `path` is a HuggingFace Hub id or a local directory. Loading takes
    seconds, so callers on the event loop should run this in a thread.
    """
    with _load_lock:
        if path not in _classifiers:
            try:
                _classifiers[path] = pipeline("text-classification", model=path)
            except Exception as exc:
                raise ModelLoadError(f"Could not load a model from '{path}'") from exc
        return _classifiers[path]


class Priority(enum.IntEnum):
    """Inference queue priority. Lower values are served first."""

    PRODUCTION = 0
    SHADOW = 1


def predict(text: str, model_path: str = DEFAULT_MODEL_PATH) -> dict:
    """Classify `text` with the model at `model_path`: label, score and latency."""
    classifier = load_model(model_path)
    start = time.perf_counter()
    result = classifier(text)[0]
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

    def submit(self, text: str, model_path: str, priority: Priority) -> Future:
        future: Future = Future()
        self._queue.put((priority, next(self._sequence), text, model_path, future))
        return future

    def _run(self) -> None:
        while True:
            _, _, text, model_path, future = self._queue.get()
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(predict(text, model_path))
            except Exception as exc:
                future.set_exception(exc)


_inference_worker = _InferenceWorker()


async def predict_async(
    text: str,
    model_path: str = DEFAULT_MODEL_PATH,
    priority: Priority = Priority.PRODUCTION,
) -> dict:
    """`predict`, run on the inference thread so the event loop stays free."""
    return await asyncio.wrap_future(
        _inference_worker.submit(text, model_path, priority)
    )
