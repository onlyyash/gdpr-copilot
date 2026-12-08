"""Wire settings, retriever and models into a ready-to-run graph."""

from __future__ import annotations

from typing import Any

import numpy as np

from gdpr_copilot.config import Settings
from gdpr_copilot.embeddings import make_embedder
from gdpr_copilot.ingest import load_chunks
from gdpr_copilot.llm import GeminiLLM
from gdpr_copilot.retriever import HybridRetriever, Mode


def make_retriever(settings: Settings, mode: Mode | None = None) -> HybridRetriever:
    return HybridRetriever(
        load_chunks(settings.chunks_path),
        np.load(settings.vectors_path),
        make_embedder(settings),
        mode=mode or settings.retrieval_mode,  # type: ignore[arg-type]
    )


def make_graph(settings: Settings, retriever: HybridRetriever | None = None, agentic: bool = True) -> Any:
    from gdpr_copilot.graph import build_graph

    fb = settings.fallback_models
    return build_graph(
        retriever or make_retriever(settings),
        router=GeminiLLM(settings.router_model, settings, fb),
        grader=GeminiLLM(settings.grader_model, settings, fb),
        answerer=GeminiLLM(settings.answer_model, settings, fb),
        top_k=settings.top_k,
        max_rewrites=settings.max_rewrites,
        max_regenerations=settings.max_regenerations,
        agentic=agentic,
    )
