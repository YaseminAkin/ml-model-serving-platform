"""Integration tests for POST /predict: DB logging and shadow mirroring."""

import hashlib
import time

import pytest
from prometheus_client import REGISTRY
from sqlalchemy import text

from gateway.models.model import DEFAULT_MODEL_PATH, predict
from registry import shadow

API_KEY_HEADER = {"X-API-Key": "dev"}
IMDB_MODEL_PATH = "lvwerra/distilbert-imdb"


def _register(client, name="distilbert-sst2", version="v1", path=DEFAULT_MODEL_PATH):
    return client.post(
        "/models",
        json={"name": name, "version": version, "path": path},
        headers=API_KEY_HEADER,
    )


def _predictions_for_version(sync_engine, model_version):
    with sync_engine.connect() as conn:
        return conn.execute(
            text("SELECT * FROM predictions WHERE model_version = :v"),
            {"v": model_version},
        ).fetchall()


def test_predict_logs_to_predictions_table(client, sync_engine):
    response = client.post(
        "/predict", json={"text": "great product"}, headers=API_KEY_HEADER
    )

    assert response.status_code == 200
    rows = _predictions_for_version(sync_engine, response.json()["model_version"])
    assert len(rows) == 1
    assert rows[0].input_hash == hashlib.sha256(b"great product").hexdigest()


def test_predict_falls_back_to_default_version_with_no_registry(client):
    response = client.post(
        "/predict", json={"text": "great product"}, headers=API_KEY_HEADER
    )

    assert response.json()["model_version"] == "v1"


def test_predict_uses_current_production_version(client):
    created = _register(client, version="v2").json()
    client.put(f"/models/{created['id']}/promote", headers=API_KEY_HEADER)

    response = client.post(
        "/predict", json={"text": "great product"}, headers=API_KEY_HEADER
    )

    assert response.json()["model_version"] == "v2"


def test_predict_does_not_mirror_when_shadow_disabled(client, sync_engine, monkeypatch):
    monkeypatch.setenv("SHADOW_ENABLED", "false")
    shadow_created = _register(client, version="v-shadow").json()
    client.put(f"/models/{shadow_created['id']}/shadow", headers=API_KEY_HEADER)

    client.post("/predict", json={"text": "great product"}, headers=API_KEY_HEADER)
    time.sleep(0.5)

    assert _predictions_for_version(sync_engine, "v-shadow") == []


def test_predict_mirrors_to_shadow_when_enabled(client, sync_engine, monkeypatch):
    monkeypatch.setenv("SHADOW_ENABLED", "true")
    shadow_created = _register(client, version="v-shadow").json()
    client.put(f"/models/{shadow_created['id']}/shadow", headers=API_KEY_HEADER)

    client.post("/predict", json={"text": "great product"}, headers=API_KEY_HEADER)

    deadline = time.monotonic() + 5
    rows = []
    while time.monotonic() < deadline:
        rows = _predictions_for_version(sync_engine, "v-shadow")
        if rows:
            break
        time.sleep(0.1)

    assert len(rows) == 1
    assert rows[0].cached is False


async def test_shadow_prediction_failure_is_logged_not_raised(
    sync_engine, monkeypatch, log_entries
):
    async def broken_model(*args):
        raise RuntimeError("shadow model crashed")

    monkeypatch.setattr(shadow, "predict_async", broken_model)

    await shadow._run_shadow_prediction(
        "great product", "hash", "v-shadow", DEFAULT_MODEL_PATH
    )

    assert _predictions_for_version(sync_engine, "v-shadow") == []
    failures = [e for e in log_entries if e["event"] == "shadow_prediction_failed"]
    assert failures[0]["shadow_version"] == "v-shadow"


def test_shadow_mirror_is_dropped_once_too_many_are_pending(monkeypatch):
    monkeypatch.setenv("SHADOW_MAX_PENDING", "0")
    dropped_before = REGISTRY.get_sample_value("shadow_dropped_total") or 0.0
    pending_before = len(shadow._background_tasks)

    shadow.schedule_shadow_prediction(
        "great product", "hash", "v-shadow", DEFAULT_MODEL_PATH
    )

    assert len(shadow._background_tasks) == pending_before
    assert REGISTRY.get_sample_value("shadow_dropped_total") == dropped_before + 1


def test_promoted_version_serves_its_own_model(client):
    created = _register(client, version="v2", path=IMDB_MODEL_PATH).json()
    client.put(f"/models/{created['id']}/promote", headers=API_KEY_HEADER)

    response = client.post(
        "/predict", json={"text": "great product"}, headers=API_KEY_HEADER
    )

    expected = predict("great product", IMDB_MODEL_PATH)["score"]
    other = predict("great product", DEFAULT_MODEL_PATH)["score"]
    assert response.json()["score"] == pytest.approx(expected, abs=1e-6)
    assert response.json()["score"] != pytest.approx(other, abs=1e-6)


def test_shadow_runs_a_different_model_from_production(
    client, sync_engine, monkeypatch
):
    monkeypatch.setenv("SHADOW_ENABLED", "true")
    created = _register(client, version="v-shadow", path=IMDB_MODEL_PATH).json()
    client.put(f"/models/{created['id']}/shadow", headers=API_KEY_HEADER)

    response = client.post(
        "/predict", json={"text": "great product"}, headers=API_KEY_HEADER
    )

    deadline = time.monotonic() + 5
    rows = []
    while not rows and time.monotonic() < deadline:
        time.sleep(0.1)
        rows = _predictions_for_version(sync_engine, "v-shadow")
    expected = predict("great product", IMDB_MODEL_PATH)["score"]
    assert rows[0].output["score"] == pytest.approx(expected, abs=1e-6)
    assert rows[0].output["score"] != pytest.approx(response.json()["score"], abs=1e-6)


def test_predict_returns_503_when_the_production_model_cannot_load(client, sync_engine):
    # Only reachable by editing the table: promotion refuses such a version.
    created = _register(client, version="v-broken", path="./no-such-model").json()
    with sync_engine.begin() as conn:
        conn.execute(
            text("UPDATE models SET status = 'production' WHERE id = :id"),
            {"id": created["id"]},
        )

    response = client.post(
        "/predict", json={"text": "great product"}, headers=API_KEY_HEADER
    )

    assert response.status_code == 503
