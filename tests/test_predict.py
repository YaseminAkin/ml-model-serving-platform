"""Tests for gateway.models.model.predict."""

import asyncio
import threading

import pytest

from gateway.models import model
from gateway.models.model import (
    DEFAULT_MODEL_PATH,
    ModelLoadError,
    Priority,
    load_model,
    predict,
    predict_async,
)


def test_positive_sentiment_returns_positive_label() -> None:
    result = predict("I absolutely love this product, it works great!")

    assert result["label"] == "POSITIVE"
    assert result["score"] > 0.5


def test_negative_sentiment_returns_negative_label() -> None:
    result = predict("This is terrible, I hate how badly it performs.")

    assert result["label"] == "NEGATIVE"
    assert result["score"] > 0.5


def test_result_contains_exactly_required_keys() -> None:
    result = predict("The weather is fine today.")

    assert set(result.keys()) == {"label", "score", "latency_ms"}


def test_score_is_float_between_zero_and_one() -> None:
    result = predict("The weather is fine today.")

    assert isinstance(result["score"], float)
    assert 0.0 <= result["score"] <= 1.0


def test_latency_ms_is_positive_float() -> None:
    result = predict("The weather is fine today.")

    assert isinstance(result["latency_ms"], float)
    assert result["latency_ms"] > 0


async def test_predict_async_runs_on_the_inference_thread(monkeypatch) -> None:
    threads = []

    def fake_classifier(text):
        threads.append(threading.current_thread().name)
        return [{"label": "POSITIVE", "score": 0.9}]

    monkeypatch.setattr(model, "load_model", lambda path: fake_classifier)

    result = await predict_async("great product")

    assert result["label"] == "POSITIVE"
    assert threads[0].startswith("inference")
    assert threads[0] != threading.current_thread().name


async def test_production_inference_jumps_ahead_of_queued_shadow_work(
    monkeypatch,
) -> None:
    busy, release = threading.Event(), threading.Event()
    served = []

    def fake_classifier(text):
        if text == "already running":
            busy.set()
            release.wait(timeout=5)
        served.append(text)
        return [{"label": "POSITIVE", "score": 0.9}]

    monkeypatch.setattr(model, "load_model", lambda path: fake_classifier)

    running = asyncio.ensure_future(predict_async("already running"))
    await asyncio.to_thread(busy.wait, 5)
    shadow = asyncio.ensure_future(predict_async("shadow", priority=Priority.SHADOW))
    await asyncio.sleep(0)
    production = asyncio.ensure_future(predict_async("production"))
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(running, shadow, production)

    assert served == ["already running", "production", "shadow"]


def test_model_is_loaded_once_per_path() -> None:
    assert load_model(DEFAULT_MODEL_PATH) is load_model(DEFAULT_MODEL_PATH)


def test_unknown_model_path_raises_model_load_error() -> None:
    with pytest.raises(ModelLoadError, match="no-such-model"):
        load_model("./no-such-model")
