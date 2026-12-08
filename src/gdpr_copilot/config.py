from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]

# USD per 1M tokens (input, output). Source: ai.google.dev/gemini-api/docs/pricing (Dec 2026).
PRICES: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.6-flash": (1.50, 7.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-embedding-001": (0.15, 0.0),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    google_api_key: str = ""

    # Per-step model routing. Each step can use a different model; on the free tier
    # flash-lite is the fastest and most available, so it is the default everywhere.
    router_model: str = "gemini-3.5-flash-lite"
    grader_model: str = "gemini-3.5-flash-lite"
    answer_model: str = "gemini-3.5-flash-lite"
    fallback_models: list[str] = ["gemini-3.6-flash"]
    llm_timeout_s: int = 20
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768

    retrieval_mode: str = "vector"  # "vector" | "hybrid" | "bm25", chosen from evals
    top_k: int = 6
    max_rewrites: int = 1
    max_regenerations: int = 1

    # Simple per-client rate limit for the public demo.
    rate_limit_requests: int = 20
    rate_limit_window_s: int = 600

    source_html: Path = ROOT / "data" / "gdpr.html"
    chunks_path: Path = ROOT / "data" / "chunks.jsonl"
    vectors_path: Path = ROOT / "data" / "vectors.npy"
    static_dir: Path = Path(__file__).parent / "static"


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES.get(model, (0.0, 0.0))
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
