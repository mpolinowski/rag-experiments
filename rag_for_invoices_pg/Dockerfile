# rag-for-invoices — chat API + in-process MCP + batch ingestion, one image.
#
#   docker build -t rag-for-invoices .
#   docker run --rm -p 8000:8000 -v rfinv-data:/data rag-for-invoices
#
# DATA_DIR=/data keeps the stores (inbox/outbox/db) OUT of the image: a
# rebuild never loses invoice data, and the app + a one-shot
# `rag-for-invoices process-inbox` run share them through the same volume.

FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data

# opencv-python (full, non-headless — the codebase imports cv2) needs the
# system GL stack; slim doesn't ship it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# uv is the installer (pyproject uses the uv_build backend, which uv runs
# natively without a PEP 517 bridge).
RUN pip install --no-cache-dir uv

WORKDIR /srv/rag-for-invoices

COPY pyproject.toml README.md ./
COPY src ./src
RUN uv pip install --system --no-cache .

# Non-root: the app never needs to write outside DATA_DIR.
RUN useradd --create-home appuser \
    && mkdir -p /data \
    && chown appuser:appuser /data
USER appuser
VOLUME ["/data"]

EXPOSE 8000

# workers=1 is load-bearing: session memory is per-process (spec §6).
CMD ["uvicorn", "rag_for_invoices.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
