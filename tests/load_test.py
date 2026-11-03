"""Locust load test for the gateway.

Simulated API callers send sentiment requests, mostly drawn from a fixed
pool of review-like sentences so that repeats hit the Redis cache, the way
recurring real-world inputs would. A share of requests use never-seen text
and always miss. An occasional operator checks /eval/summary.

Against a running stack (`make up`), with the README's settings:

    make load-test

which runs:

    locust -f tests/load_test.py --host http://localhost:8000 \
        --headless --users 50 --spawn-rate 10 --run-time 2m

Locust prints latency percentiles and error rates per endpoint. The cache
hit rate for the run is printed at the end, computed from /metrics/cache
counters snapshotted when the run starts and stops.
"""

import os
import random
import uuid

import requests
from locust import HttpUser, between, events, task

API_KEY = os.environ.get("API_KEY", "dev")

# Share of /predict calls whose text has never been seen before.
UNIQUE_FRACTION = float(os.environ.get("LOAD_UNIQUE_FRACTION", "0.2"))

_SUBJECTS = [
    "The product",
    "This film",
    "The service",
    "Customer support",
    "The new update",
    "The delivery",
    "This restaurant",
    "The battery life",
    "The app",
    "Our hotel room",
]
_VERDICTS = [
    "was fantastic",
    "was a complete waste of money",
    "exceeded my expectations",
    "was disappointing",
    "works exactly as described",
    "broke after two days",
    "is worth every penny",
    "was painfully slow",
    "made my week",
    "could have been better",
]
TEXT_POOL = [f"{subject} {verdict}." for subject in _SUBJECTS for verdict in _VERDICTS]

_cache_stats_at_start: dict = {}


class ApiCaller(HttpUser):
    wait_time = between(0.5, 1.5)

    def on_start(self) -> None:
        self.client.headers.update({"X-API-Key": API_KEY})

    @task(10)
    def predict(self) -> None:
        text = random.choice(TEXT_POOL)
        if random.random() < UNIQUE_FRACTION:
            text = f"{text} (order {uuid.uuid4().hex[:8]})"
        self.client.post("/predict", json={"text": text})

    @task(1)
    def eval_summary(self) -> None:
        self.client.get("/eval/summary")


def _cache_stats(host: str) -> dict:
    return requests.get(f"{host}/metrics/cache", timeout=5).json()


@events.test_start.add_listener
def _snapshot_cache_stats(environment, **kwargs) -> None:
    _cache_stats_at_start.update(_cache_stats(environment.host))


@events.test_stop.add_listener
def _report_cache_hit_rate(environment, **kwargs) -> None:
    end = _cache_stats(environment.host)
    hits = end["total_hits"] - _cache_stats_at_start.get("total_hits", 0)
    misses = end["total_misses"] - _cache_stats_at_start.get("total_misses", 0)
    total = hits + misses
    rate = hits / total if total else 0.0
    print(f"\nCache during this run: {hits} hits, {misses} misses, hit rate {rate:.1%}")
