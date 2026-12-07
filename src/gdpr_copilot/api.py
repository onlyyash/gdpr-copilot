"""FastAPI service exposing the LangGraph agent."""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from gdpr_copilot.config import Settings

logger = logging.getLogger("gdpr_copilot")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Citation(BaseModel):
    article: int
    title: str
    url: str


class UsageOut(BaseModel):
    step: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    route: str
    steps: list[str]
    usage: list[UsageOut]
    total_cost_usd: float
    latency_ms: int


class RateLimiter:
    """Sliding-window limit per client, protecting the shared API key."""

    def __init__(self, limit: int, window_s: int) -> None:
        self.limit, self.window = limit, window_s
        self.calls: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        q = self.calls[key]
        while q and now - q[0] > self.window:
            q.popleft()
        if len(q) >= self.limit:
            return False
        q.append(now)
        return True


def article_url(n: int) -> str:
    return f"https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32016R0679#art_{n}"


def create_app(
    settings: Settings | None = None, graph: Any = None, titles: dict[int, str] | None = None
) -> FastAPI:
    settings = settings or Settings()
    state: dict[str, Any] = {"graph": graph, "titles": titles}

    @asynccontextmanager
    async def lifespan(_: FastAPI):  # type: ignore[no-untyped-def]
        if state["graph"] is None:
            from gdpr_copilot.app_factory import make_graph

            state["graph"] = make_graph(settings)
        if state["titles"] is None:
            from gdpr_copilot.ingest import load_chunks

            state["titles"] = {c.article: c.title for c in load_chunks(settings.chunks_path)}
        yield

    app = FastAPI(
        title="GDPR Copilot",
        description="Agentic RAG over the GDPR with LangGraph: routing, hybrid search, "
        "relevance grading, query rewriting and citation checks.",
        lifespan=lifespan,
    )
    limiter = RateLimiter(settings.rate_limit_requests, settings.rate_limit_window_s)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask", response_model=AskResponse)
    async def ask(body: AskRequest, request: Request) -> AskResponse:
        client = request.headers.get("x-forwarded-for", request.client.host if request.client else "?")
        if not limiter.allow(client.split(",")[0].strip()):
            raise HTTPException(429, "Too many questions. Please wait a few minutes.")
        start = time.perf_counter()
        try:
            res = await run_in_threadpool(state["graph"].invoke, {"question": body.question})
        except Exception as exc:
            logger.exception("graph failed")
            raise HTTPException(502, f"The model is unavailable right now ({type(exc).__name__}).") from exc
        usage = [UsageOut(**u) for u in res.get("usage", [])]
        titles = state["titles"] or {}
        return AskResponse(
            answer=res["answer"],
            citations=[
                Citation(article=a, title=titles.get(a, ""), url=article_url(a))
                for a in res.get("citations", [])
            ],
            route=res.get("route", ""),
            steps=res.get("trace", []),
            usage=usage,
            total_cost_usd=round(sum(u.cost_usd for u in usage), 6),
            latency_ms=int((time.perf_counter() - start) * 1000),
        )

    if (settings.static_dir / "index.html").exists():
        app.mount("/", StaticFiles(directory=settings.static_dir, html=True), name="ui")
    return app


app = create_app()
