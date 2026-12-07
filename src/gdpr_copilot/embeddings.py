"""Embedding helpers (Gemini embeddings via LangChain)."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from gdpr_copilot.config import Settings
    from gdpr_copilot.ingest import Chunk


class Embedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


def make_embedder(settings: Settings, task: str = "RETRIEVAL_QUERY") -> Embedder:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    from pydantic import SecretStr

    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=SecretStr(settings.google_api_key),  # type: ignore[call-arg]
        task_type=task,
        output_dimensionality=settings.embedding_dim,
    )


def normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.asarray(vectors / np.where(norms == 0, 1, norms), dtype=np.float32)


def build_embeddings(chunks: list[Chunk], settings: Settings, batch: int = 45) -> None:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    embedder = make_embedder(settings, task="RETRIEVAL_DOCUMENT")
    assert isinstance(embedder, GoogleGenerativeAIEmbeddings)
    texts = [c.render() for c in chunks]
    out: list[list[float]] = []
    for i in range(0, len(texts), batch):
        out.extend(embedder.embed_documents(texts[i : i + batch]))
        if i + batch < len(texts):
            time.sleep(35)  # free tier: 100 embedding requests per minute
    np.save(settings.vectors_path, normalize(np.array(out, dtype=np.float32)))
    print(f"Saved {len(out)} vectors to {settings.vectors_path}")
