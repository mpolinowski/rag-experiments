"""The embedding seam: local Ollama, one model for documents AND queries.

Deliberately dependency-light HTTP (requests), same as the rag_for_invoices
standalone ingestion scripts. Keeping queries and documents on the same model
is what makes cosine distances meaningful; swapping EMBED_MODEL requires
re-ingesting everything (and updating vector(N) in the DDL if the dim changes).
"""

from __future__ import annotations

import requests

from . import config


class EmbeddingError(RuntimeError):
    """Raised when Ollama can't produce vectors — ingestion maps this to exit 2."""


def embed(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts; returns vectors in the same order as input."""
    if not texts:
        return []
    try:
        response = requests.post(
            f"{config.OLLAMA_URL}/api/embed",
            json={"model": config.EMBED_MODEL, "input": texts},
            timeout=(10, 300),
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise EmbeddingError(f"Ollama at {config.OLLAMA_URL} failed: {exc}") from exc

    embeddings = payload.get("embeddings")
    if not isinstance(embeddings, list) or len(embeddings) != len(texts):
        raise EmbeddingError(f"Ollama returned an unexpected payload: {str(payload)[:200]}")

    vectors = [list(map(float, vec)) for vec in embeddings]
    for vec in vectors:
        if len(vec) != config.EMBED_DIM:
            raise EmbeddingError(
                f"{config.EMBED_MODEL} produced dim {len(vec)}, "
                f"but EMBED_DIM/DDL expects {config.EMBED_DIM}"
            )
    return vectors