"""Sentiment analysis inference using a HuggingFace pipeline."""

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

from transformers import pipeline

_MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

_classifier = pipeline("text-classification", model=_MODEL_NAME)

# Inference is CPU-bound, so it runs on a dedicated thread instead of the
# event loop, where it would stall every other request (cache hits, health
# checks, shadow logging) for the duration of each forward pass. A single
# thread also serialises calls into the pipeline: HuggingFace fast
# tokenizers aren't safe to call concurrently, and PyTorch already spreads
# each forward pass across cores.
_inference_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")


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


async def predict_async(text: str) -> dict:
    """`predict`, run on the inference thread so the event loop stays free."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_inference_executor, predict, text)
