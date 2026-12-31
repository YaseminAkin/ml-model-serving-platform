# ML Model Serving Platform

[![Checks](https://github.com/YaseminAkin/ml-model-serving-platform/actions/workflows/pr-checks.yml/badge.svg?branch=main)](https://github.com/YaseminAkin/ml-model-serving-platform/actions/workflows/pr-checks.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688)
![Code style: black](https://img.shields.io/badge/code%20style-black-000000)

A production-style serving stack around a HuggingFace sentiment model. It has a versioned model registry with promotion and shadow deployments, a Redis prediction cache, an async evaluation worker (model confidence plus an optional LLM judge), statistical drift detection, Prometheus + Grafana observability, structured JSON logs, and a CI/CD pipeline that ends in a Fly.io deploy.

The models are deliberately simple: two CPU-friendly DistilBERT versions, `distilbert-base-uncased-finetuned-sst-2-english` as v1 and `lvwerra/distilbert-imdb` as v2. The platform around them is the point.

![Grafana dashboard during a load test: traffic moves from v1 to v2 after a promotion, and drift alerts appear when the reviews switch to Turkish](docs/grafana.jpg)

One promotion moves the traffic from v1 to v2. Then the incoming reviews switch from English to Turkish, v2's average confidence falls from 0.93 to 0.57, and drift is flagged. For this run the drift check ran every minute instead of every hour.

**What shadow mode caught.** Before the promotion, v2 answered the same live traffic in the background. On a pool of 100 test sentences the two models disagreed on 10. Nine of those were praise such as "This restaurant exceeded my expectations.", which v2 read as negative. No caller saw those answers.

## Features

- **Model registry** with a `staging → shadow → production → archived` lifecycle, one-call promotion and instant rollback.
- **A real model per version**: each version loads its own weights from its `path`. A version whose weights don't load is refused before it can take traffic.
- **Shadow deployments**: live traffic is mirrored to a candidate version in the background. Shadow inference runs at a lower priority than production and is shed under load, so a busy shadow can't build a queue in front of real requests.
- **Prediction cache** in Redis, keyed by model version and input hash, so a promotion can never serve stale predictions.
- **Async evaluation**: a separate worker scores every logged prediction, using the model's own confidence and, optionally, an LLM-as-judge.
- **Drift detection**: an hourly job compares each version's recent confidence against its baseline and records alerts.
- **Observability**: Prometheus metrics, a Grafana dashboard provisioned from the repo (dashboard-as-code), and one structured log line per request, tagged with a request ID.
- **Load-tested**: a Locust scenario with 50 concurrent users, with [results below](#load-test).
- **CI/CD**: lint, type-check and 73 tests (with an 80% coverage floor) gate every PR. Each green commit on `main` builds an image to GHCR and deploys to Fly.io.

## Architecture

```mermaid
flowchart TB
    C([Client]) -->|POST /predict + X-API-Key| G[FastAPI gateway]
    G <-->|"key = version + sha256(text)"| R[(Redis cache)]
    G -->|which version is live?| REG[Model registry]
    G -->|production, high priority| I[Inference thread]
    G -. mirrored, low priority, shed under load .-> I
    G -->|log prediction| DB[(PostgreSQL)]
    REG --- DB
    G -->|/metrics| P[Prometheus] --> GF[Grafana]
    subgraph Background workers
        W[Eval worker]
        D[Drift detector<br/>hourly]
    end
    DB --> W
    W -->|confidence + LLM-judge scores| DB
    DB --> D
    D -->|drift alerts| DB
```

**What happens on `POST /predict`**

1. The request gets an ID (the caller's `X-Request-ID`, or a fresh UUID4), which is echoed back in the response headers and attached to every log line.
2. The API key is checked (`X-API-Key` header).
3. The gateway looks up the current production version in the registry.
4. It checks Redis for `prediction:{version}:{sha256(text)}`. On a hit it returns straight away. On a miss it queues the text on the inference thread and caches the result for an hour.
5. The prediction is logged to Postgres with its latency and cache status.
6. If shadow mode is on and a shadow version is registered, the same input is queued for inference again at shadow priority and logged under the shadow version. Failures there are logged and swallowed, never raised to the caller.

## Model lifecycle

```mermaid
stateDiagram-v2
    [*] --> staging: POST /models
    staging --> shadow: PUT /models/{id}/shadow
    shadow --> staging: another version takes the shadow slot
    staging --> production: PUT /models/{id}/promote
    shadow --> production: PUT /models/{id}/promote
    production --> archived: another version is promoted
    archived --> production: promote again (rollback)
```

At most one version can be in production and at most one in shadow at any time. The registry enforces this with row locks, and partial unique indexes in Postgres back it up if two requests race.

## Evaluation and drift

| | Eval worker (`eval/worker.py`) | Drift detector (`eval/drift.py`) |
| --- | --- | --- |
| Runs | Batches of 20, back to back while there's a backlog, then every 5 s once caught up | Every hour |
| Reads | Predictions without an eval score yet | Confidence scores per model version |
| Does | Writes a **confidence** score for every prediction and, if `OPENAI_API_KEY` is set, an **LLM-judge** score (`gpt-4o-mini`, JSON mode, temperature 0) | Compares the mean of the first 500 scores (baseline) with the latest 500 (rolling) and writes a `drift_alert` when they differ by more than 0.1 |
| On failure | Skips the score and keeps going | Logs and retries next cycle |

`GET /eval/summary` also computes drift live, as `ok`, `warning` (over half the threshold) or `alert`. That way it's never up to an hour stale. Because scoring reads from the database rather than the live request, evaluations can be re-run over historical predictions.

## Observability

### Metrics

| Metric | Type | What it measures |
| --- | --- | --- |
| `request_count` | Counter | Prediction requests, by `model_version` and `status_code` |
| `inference_latency_seconds` | Histogram | Model inference time. Cache hits are excluded, so this measures the model, not Redis |
| `cache_hit_total` | Counter | Prediction cache hits |
| `shadow_dropped_total` | Counter | Shadow mirrors skipped because too many were already in flight |
| `active_model_version` | Gauge | `1` for the version currently in production, `0` for the others |

The Grafana dashboard (`infra/grafana/dashboard.json`) and its data sources are provisioned automatically. It shows:
- requests per second by model version
- p50, p95 and p99 inference latency
- cache hit rate
- a drift-alert table read straight from Postgres

### Logs

Everything logs through [structlog](https://www.structlog.org/), including uvicorn and SQLAlchemy, so every line has the same shape. The gateway writes one line per request:

```json
{"event": "request", "method": "POST", "path": "/predict", "status_code": 200, "latency_ms": 17.89,
 "model_version": "v1", "input_length": 29, "cache_hit": false,
 "request_id": "ea94638f-7112-428b-b34c-1d3092ab3cde", "level": "info",
 "logger": "gateway.middleware", "timestamp": "2026-11-03T13:39:24.872771Z"}
```

`LOG_FORMAT=json` (the default in Docker and on Fly.io) writes one JSON object per line for a log aggregator. `LOG_FORMAT=pretty` (the local default) writes coloured, human-readable lines. Health checks and Prometheus scrapes are logged at `DEBUG` so they don't drown out real traffic.

## API

Interactive docs are served at `/docs`. Endpoints marked 🔑 need the `X-API-Key` header.

| Method | Path | Key | Description |
| --- | --- | :---: | --- |
| `POST` | `/predict` | 🔑 | Classify text and return label, score, model version, cache status and latency |
| `POST` | `/models` | 🔑 | Register a model version (starts in `staging`) |
| `GET` | `/models` | 🔑 | List registered versions, newest first |
| `PUT` | `/models/{id}/shadow` | 🔑 | Load a version's weights and make it the shadow candidate |
| `PUT` | `/models/{id}/promote` | 🔑 | Load a version's weights and promote it to production (the previous one is archived) |
| `GET` | `/eval/summary` | 🔑 | Per-version prediction count, average confidence and live drift status |
| `GET` | `/eval/predictions?version=` | 🔑 | Paginated prediction browser with confidence and LLM-judge scores |
| `GET` | `/alerts` | 🔑 | Drift alert history, newest first |
| `GET` | `/metrics/cache` | | Cache hit rate and totals |
| `GET` | `/metrics` | | Prometheus scrape endpoint |
| `GET` | `/health` | | Liveness check |

```bash
curl -s localhost:8000/predict \
  -H "X-API-Key: dev" -H "Content-Type: application/json" \
  -d '{"text": "The new release is fantastic"}'
```

Example response:

```json
{
  "label": "POSITIVE",
  "score": 0.9998,
  "model_version": "v1",
  "cached": false,
  "latency_ms": 41.7
}
```

<details>
<summary><b>Walkthrough: shadow-test a new version, then promote it</b></summary>

Start the stack with `SHADOW_ENABLED=true make up`, then:

```bash
KEY='X-API-Key: dev'
JSON='Content-Type: application/json'

# v1 was fine-tuned on SST-2 (short review snippets), v2 on IMDb (full reviews). Put v1 live
curl -s -X POST localhost:8000/models -H "$KEY" -H "$JSON" \
  -d '{"name": "sentiment", "version": "v1", "path": "distilbert-base-uncased-finetuned-sst-2-english"}'
curl -s -X POST localhost:8000/models -H "$KEY" -H "$JSON" \
  -d '{"name": "sentiment", "version": "v2", "path": "lvwerra/distilbert-imdb"}'
curl -s -X PUT localhost:8000/models/1/promote -H "$KEY"

# Mirror live traffic to v2. Its weights are loaded first; responses still come from v1
curl -s -X PUT localhost:8000/models/2/shadow -H "$KEY"

# ...send some /predict traffic, then compare the two versions
curl -s localhost:8000/eval/summary -H "$KEY"

# Happy with v2? Promote it. v1 is archived, and promoting v1 again rolls back.
curl -s -X PUT localhost:8000/models/2/promote -H "$KEY"
```

</details>

## Running it locally

All you need is Docker. Three commands bring up the whole system: Postgres, Redis, a one-shot migration job, the gateway, the eval worker, the drift detector, Prometheus and Grafana.

```bash
git clone https://github.com/YaseminAkin/ml-model-serving-platform.git
cd ml-model-serving-platform
make up      # docker compose -f infra/docker-compose.yml up -d
```

| Service | URL |
| --- | --- |
| Gateway + API docs | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 |
| Grafana (anonymous view; admin login `admin` / `admin`) | http://localhost:3000 |

The first build downloads CPU-only PyTorch and bakes the weights of both models into the image, so it takes a few minutes. After that the gateway starts in seconds and never needs the HuggingFace Hub. `make logs` follows the gateway and worker logs, and `make down` stops everything.

### Developing without Docker for the app

You need Python 3.11+. Run Postgres and Redis in Docker and the app on your machine, with hot reload:

```bash
make install-dev        # package + dev tools + pre-commit hooks
cp .env.example .env    # optional: change settings
docker compose -f infra/docker-compose.yml up -d postgres redis
alembic upgrade head    # create the database schema
uvicorn gateway.main:app --reload
```

Start the background workers in their own terminals:

```bash
python -m eval.worker   # scores new predictions
python -m eval.drift    # hourly drift check
```

### Configuration

All settings come from environment variables, and `.env` is loaded automatically. `.env.example` lists every variable with its default.

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | local Compose Postgres | Postgres connection (asyncpg driver) |
| `REDIS_URL` | `redis://localhost:6379` | Redis connection |
| `API_KEY` | `dev` | Key expected in `X-API-Key` |
| `LOG_LEVEL` / `LOG_FORMAT` | `INFO` / `pretty` | Log verbosity, and `json` or `pretty` output (`json` in Docker and on Fly.io) |
| `SHADOW_ENABLED` | `false` | Mirror traffic to the shadow version |
| `SHADOW_MAX_PENDING` | `100` | In-flight shadow mirrors allowed before new ones are dropped |
| `OPENAI_API_KEY` | not set | Turns on LLM-judge scoring |
| `OPENAI_EVAL_MODEL` | `gpt-4o-mini` | Judge model |
| `EVAL_POLL_INTERVAL_SECONDS` / `EVAL_BATCH_SIZE` | `5` / `20` | Eval worker idle poll interval and batch size |
| `DRIFT_CHECK_INTERVAL_SECONDS` | `3600` | Drift check cadence |
| `DRIFT_WINDOW_SIZE` / `DRIFT_THRESHOLD` | `500` / `0.1` | Baseline and rolling window size, and the alert threshold |

In Docker Compose, `API_KEY`, `SHADOW_ENABLED`, `LOG_LEVEL`, `LOG_FORMAT` and `OPENAI_API_KEY` are read from your shell, e.g. `SHADOW_ENABLED=true make up`.

## Load test

`tests/load_test.py` is a [Locust](https://locust.io/) scenario: 50 concurrent users for 2 minutes, each sending `POST /predict` and `GET /eval/summary` in a 10:1 mix, with 0.5–1.5 s between requests. 80% of the texts come from a pool of 100 review-style sentences, so repeats hit the cache the way recurring real inputs would. The other 20% are unique. With the stack running:

```bash
pip install -e ".[load]"
make load-test
```

Results from a fresh stack (v1 in production, v2 registered as the shadow, both serving the same DistilBERT weights at the time), with the stack in Docker Compose and Locust on the host. Measured on an Apple M4, Docker Desktop VM with 10 CPUs and 8 GB:

| | Shadow mode off | Shadow mode on |
| --- | ---: | ---: |
| Throughput | 48.3 req/s | 47.6 req/s |
| `/predict` p50 / p95 / p99 | 5 / 68 / 180 ms | 6 / 110 / 310 ms |
| `/eval/summary` p95 | 17 ms | 32 ms |
| Cache hit rate | 77% | 79% |
| Error rate | 0% (0 of 5,785) | 0% (0 of 5,702) |
| Shadow predictions logged / dropped | – | 2,264 / 2,938 |

The eval worker kept up in both runs: 3 s after each run ended, no prediction was left unscored.

With shadow mode on, the single inference thread is saturated. 56% of the mirrors were shed, and production p95 rose by about 40 ms, because a production cache miss can still wait for the one shadow inference already running. Before the priority queue and shedding were added, the same scenario gave a 2.4 s p95 (see below).

<details>
<summary><b>What the load test caught</b></summary>

The first runs found three problems that the unit tests couldn't:

- **Shadow mode was not free.** Every request, cache hits included, queued a shadow inference on the same inference thread as production. Shadow demand outran what one CPU model can serve, so production cache misses waited behind a growing shadow backlog: `/predict` p95 went from 51 ms to **2.4 s** and throughput fell by a third. Now production inference always jumps the queue, and shadow mirrors past `SHADOW_MAX_PENDING` are dropped and counted in `shadow_dropped_total`. The same scenario now gives a 110 ms p95 at 47.6 req/s.
- **The eval worker capped out at 4 predictions/s.** It scored a batch of 20, then always slept 5 s. Under ~45 req/s it scored 567 of 5,304 predictions during a run. It now goes straight back for more while batches come back full. The same backlog then cleared at about 2,200 predictions/s.
- **`eval_results.prediction_id` had no index.** Postgres doesn't index foreign keys automatically, and every eval query joins on that column, so `/eval/summary` got slower as the tables grew (p95 up to 520 ms). A migration adds the index.

</details>

## Development

```bash
make lint        # ruff
make format      # black + ruff --fix
make typecheck   # mypy
make test        # pytest (needs Postgres + Redis running)
make test-cov    # pytest with coverage (fails under 80%)
make load-test   # Locust, against a running stack
```

The tests are integration tests. They run against real Postgres and Redis, and wipe tables and the cache between tests.

## CI/CD

```mermaid
flowchart LR
    PR([Pull request]) --> CH
    M([Push to main]) --> CH[Checks<br/>ruff · black · mypy<br/>pytest, ≥80% coverage]
    CH -->|green on main| B[Build<br/>image → GHCR]
    B -->|success| D[Deploy<br/>Fly.io]
```

| Workflow | Trigger | What it does |
| --- | --- | --- |
| `pr-checks.yml` | Every PR and push to `main` | ruff, black and mypy, then the test suite against Postgres 16 and Redis 7 service containers, after applying the Alembic migrations |
| `build.yml` | Checks passing on `main` | Builds the multi-stage image and pushes it to `ghcr.io/yaseminakin/ml-model-serving-platform`, tagged `sha-<commit>` and `latest` |
| `deploy.yml` | Build succeeding | `flyctl deploy`. Skipped, not failed, until a `FLY_API_TOKEN` secret exists |

Chaining the workflows means an image is never published, and nothing is deployed, from a commit that failed a check.

## Deploying to Fly.io

`fly.toml` runs the same image as three process groups (`app`, `worker`, `drift`), mirroring the Compose services. It applies migrations as the release command before each rollout, and lets Fly's managed Prometheus scrape `/metrics`. The gateway machine gets 1 GB of memory for PyTorch and one model, so raise it before turning on shadow mode. The workers never load the model and get 256 MB.

One-time setup with [`flyctl`](https://fly.io/docs/flyctl/install/):

```bash
fly launch --no-deploy        # keep the existing fly.toml; pick a unique app name
fly secrets set \
  DATABASE_URL='postgresql+asyncpg://USER:PASSWORD@HOST:5432/DBNAME' \
  REDIS_URL='redis://default:PASSWORD@HOST:6379' \
  API_KEY="$(openssl rand -hex 24)"
fly deploy
```

Any Postgres and Redis that Fly machines can reach will do, for example Fly's managed Postgres and Upstash Redis (`fly redis create`). Keep the `postgresql+asyncpg://` scheme. Migrations swap it for psycopg2 automatically.

For continuous deployment, create a deploy token with `fly tokens create deploy` and save it as the `FLY_API_TOKEN` repository secret. From then on, every green commit on `main` deploys.

## Design decisions

### Why these tools

- **Why FastAPI?** It's async by default, so one process can wait on Redis, Postgres and the inference thread at the same time, and it validates requests with Pydantic and serves OpenAPI docs at `/docs` out of the box. Flask needs an extension for each of those.
- **Why Redis for the cache?** Per-key TTLs, sub-millisecond lookups, and atomic counters for the hit rate. It's also shared, so every gateway replica sees the same cache, where an in-process cache would be per replica and empty after every deploy.
- **Why Postgres with Alembic migrations?** The registry needs transactions, row locks and partial unique indexes to guarantee one production version. Migrations give the schema a reviewable history, applied the same way locally, in CI and in the Fly release command.
- **Why async evaluation?** An LLM-judge call takes hundreds of milliseconds and can fail. On the request path it would add both latency and a failure mode. Scoring from the database also means new scoring methods can be back-filled over historical predictions.
- **Why a multi-stage Docker build?** The builder stage has compilers and build tooling. The runtime stage copies only the installed packages, the app and the model weights. Installing CPU-only PyTorch matters even more: the default x86_64 wheel bundles several GB of CUDA libraries a CPU service never loads. With one model baked in, the image was about 620 MB compressed.
- **Why dashboard-as-code?** A dashboard built by clicking around Grafana disappears with its container. Committed as JSON and YAML, it's reproducible, reviewable and version-controlled.
- **Why structured logs?** A log aggregator can filter JSON by `model_version` or follow one `request_id` across lines without regex. Plain-text logs can't be queried like that.

### How it behaves

- **Inference runs on one dedicated thread.** On the event loop, each forward pass would stall every other request, including cache hits and health checks. One thread also serialises calls into the pipeline, because HuggingFace fast tokenizers aren't safe to call concurrently, and PyTorch already spreads each forward pass across cores.
- **Shadow traffic is best-effort.** Mirrors are fire-and-forget tasks, held by a strong reference so they aren't garbage-collected. Their inference is queued behind production work, and past `SHADOW_MAX_PENDING` in-flight mirrors new ones are dropped and counted. The caller never waits for a shadow result or sees its errors. At worst, a cache miss waits for the one shadow inference already running.
- **Cache keys include the model version.** Promoting a version can't return predictions cached under the old one. If Redis fails, the request is treated as a cache miss instead of an error.
- **"One production version" is guaranteed by the database.** Application logic takes row locks, and partial unique indexes on `status` catch concurrent promotions.
- **Drift is computed in SQL.** Windowed `AVG()` subqueries return two numbers per version, instead of pulling hundreds of rows into Python.
- **Request logging is pure ASGI middleware.** Starlette's `BaseHTTPMiddleware` runs the endpoint in a child task, so fields the endpoint binds to the log context (model version, cache hit) would never reach the request's log line.
- **Weights load before traffic moves.** Promoting or shadowing a version loads its model first, off the event loop. If that fails, the API returns 422 and the current version keeps serving. Live versions are also loaded at startup.
- **Containers are self-contained.** The weights of the models listed in `infra/Dockerfile` are baked into the image and the Hub is switched to offline mode, so startup doesn't depend on a third-party download and every replica serves identical weights.

## Project structure

```text
gateway/        FastAPI app: routers (predict, models, eval), auth, cache, metrics,
                logging config, request-logging middleware, model wrapper
registry/       Model version lifecycle and shadow mirroring
eval/           Eval worker, scorers (confidence, LLM judge), drift detector
db/             SQLAlchemy models and Alembic migrations
infra/          Dockerfile (multi-stage, non-root), Docker Compose, Prometheus and Grafana config
tests/          Integration tests (pytest + pytest-asyncio) and the Locust load test
fly.toml        Fly.io app config
```

## Roadmap

- Report how often the shadow agrees with production on the same input, not only each version's average confidence.
- Unload the weights of archived versions. Every model loaded since startup stays in memory.
- Re-run the load test with two different models.
- Give shadow inference its own capacity (a second pipeline or machine), so it neither adds tail latency to production nor sheds most mirrors at peak load.
- Per-key rate limiting in the gateway.
- Host a live instance.
