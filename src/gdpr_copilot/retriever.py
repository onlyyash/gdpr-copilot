"""Retrieval over GDPR chunks: Qdrant vector search, BM25, or both fused with RRF.

Evals showed Gemini embeddings alone rank best on this corpus (see evals/results.md),
so "vector" is the default; explicit article references ("Art. 28") are always pinned first.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

from gdpr_copilot.embeddings import Embedder, normalize
from gdpr_copilot.ingest import Chunk

Mode = Literal["hybrid", "vector", "bm25"]
TOKEN = re.compile(r"[a-z0-9]+")
ARTICLE_REF = re.compile(r"\b(?:article|art\.?)\s*(\d{1,2})\b", re.I)
COLLECTION = "gdpr"


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[Hit]: ...


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal rank fusion: score = sum of 1 / (k + rank) across rankings."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return scores


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        vectors: np.ndarray,
        embedder: Embedder,
        mode: Mode = "vector",
        candidates: int = 20,
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        self.chunks = chunks
        self.embedder = embedder
        self.mode = mode
        self.candidates = candidates
        self.bm25 = BM25Okapi([tokenize(c.render()) for c in chunks])
        self.qdrant = QdrantClient(":memory:")
        self.qdrant.create_collection(
            COLLECTION, vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE)
        )
        self.qdrant.upsert(
            COLLECTION,
            points=[
                PointStruct(id=i, vector=v.tolist(), payload={"article": c.article})
                for i, (c, v) in enumerate(zip(chunks, vectors, strict=True))
            ],
        )

    def _vector_ranking(self, query: str) -> list[int]:
        q = normalize(np.array(self.embedder.embed_query(query), dtype=np.float32))
        res = self.qdrant.query_points(COLLECTION, query=q.tolist(), limit=self.candidates)
        return [int(p.id) for p in res.points]

    def _bm25_ranking(self, query: str) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(scores)[::-1][: self.candidates]]

    def _article_refs(self, query: str) -> list[int]:
        """Chunks of articles named explicitly in the query, e.g. 'Article 28(3)'."""
        wanted = [int(n) for n in ARTICLE_REF.findall(query)]
        return [i for n in wanted for i, c in enumerate(self.chunks) if c.article == n]

    def search(self, query: str, k: int) -> list[Hit]:
        rankings: list[list[int]] = []
        if self.mode in ("hybrid", "vector"):
            rankings.append(self._vector_ranking(query))
        if self.mode in ("hybrid", "bm25"):
            rankings.append(self._bm25_ranking(query))
        fused = rrf(rankings)
        ranked = sorted(fused, key=lambda i: fused[i], reverse=True)
        pinned = self._article_refs(query)
        best = (pinned + [i for i in ranked if i not in pinned])[:k]
        return [Hit(self.chunks[i], fused.get(i, 1.0)) for i in best]
