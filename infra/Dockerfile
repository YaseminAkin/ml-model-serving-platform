# syntax=docker/dockerfile:1

FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch. The default PyPI wheel on x86_64 bundles CUDA libraries
# worth several GB that a CPU-only service never loads.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml .
RUN pip install -e .

# Bake the model weights into the image, so containers start without
# reaching the HuggingFace Hub and every replica serves identical weights.
# The Hub is offline at runtime, so only the models listed here can be
# registered by Hub id and served. The first must match DEFAULT_MODEL_PATH in
# gateway/models/model.py.
ARG MODELS="distilbert-base-uncased-finetuned-sst-2-english lvwerra/distilbert-imdb"
RUN python -c "import sys; from transformers import pipeline; [pipeline('text-classification', model=m) for m in sys.argv[1:]]" ${MODELS}

COPY . .


FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf-cache \
    HF_HUB_OFFLINE=1 \
    LOG_FORMAT=json

RUN useradd --create-home --shell /usr/sbin/nologin appuser

WORKDIR /app

COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder --chown=appuser:appuser /opt/hf-cache /opt/hf-cache
COPY --from=builder --chown=appuser:appuser /app /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "gateway.main:app", "--host", "0.0.0.0", "--port", "8000"]
