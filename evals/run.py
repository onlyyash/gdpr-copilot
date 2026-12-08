"""Evaluate retrieval (BM25 vs vector vs hybrid) and the full pipeline (naive vs agentic RAG).

Run: uv run python evals/run.py [--skip-e2e]
Writes evals/results.md and evals/results.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from gdpr_copilot.app_factory import make_graph
from gdpr_copilot.config import Settings
from gdpr_copilot.embeddings import make_embedder
from gdpr_copilot.ingest import load_chunks
from gdpr_copilot.retriever import HybridRetriever

HERE = Path(__file__).parent


class CachedEmbedder:
    """Caches query embeddings on disk and waits out free-tier rate limits."""

    path = HERE / ".embedding_cache.json"

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.cache: dict[str, list[float]] = json.loads(self.path.read_text()) if self.path.exists() else {}

    def embed_query(self, text: str) -> list[float]:
        if text not in self.cache:
            for attempt in range(4):
                try:
                    self.cache[text] = self.inner.embed_query(text)
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(60)
            self.path.write_text(json.dumps(self.cache))
        return self.cache[text]


def load_questions(name: str = "questions.jsonl") -> list[dict[str, Any]]:
    with (HERE / name).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def eval_retrieval(settings: Settings, embedder: CachedEmbedder, qs: list[dict[str, Any]]) -> dict:
    chunks, vectors = load_chunks(settings.chunks_path), np.load(settings.vectors_path)
    out: dict[str, dict[str, float]] = {}
    for mode in ("bm25", "vector", "hybrid"):
        r = HybridRetriever(chunks, vectors, embedder, mode=mode)  # type: ignore[arg-type]
        hits, rr = [], []
        for q in qs:
            arts = [h.chunk.article for h in r.search(q["q"], settings.top_k)]
            ranks = [arts.index(a) + 1 for a in q["articles"] if a in arts]
            hits.append(1.0 if ranks else 0.0)
            rr.append(1.0 / min(ranks) if ranks else 0.0)
        out[mode] = {"hit@k": statistics.mean(hits), "mrr": statistics.mean(rr)}
        print(f"retrieval {mode:6s} hit@{settings.top_k}={out[mode]['hit@k']:.2f} mrr={out[mode]['mrr']:.2f}")
    return out


def run_one(graph: Any, q: str) -> tuple[dict[str, Any], float]:
    for attempt in range(3):
        try:
            t = time.perf_counter()
            res = graph.invoke({"question": q})
            return res, time.perf_counter() - t
        except RuntimeError as exc:  # rate limited: wait and retry
            print(f"  retry {attempt + 1}: {str(exc)[:80]}", file=sys.stderr)
            time.sleep(40)
    raise RuntimeError(f"failed: {q}")


def eval_pipeline(settings: Settings, embedder: CachedEmbedder, qs: list[dict[str, Any]]) -> dict:
    chunks, vectors = load_chunks(settings.chunks_path), np.load(settings.vectors_path)
    retriever = HybridRetriever(chunks, vectors, embedder, mode=settings.retrieval_mode)  # type: ignore[arg-type]
    out: dict[str, Any] = {}
    for name, agentic in (("naive", False), ("agentic", True)):
        graph = make_graph(settings, retriever=retriever, agentic=agentic)
        rows = []
        for q in qs:
            res, secs = run_one(graph, q["q"])
            off = bool(q.get("off_topic"))
            cited = res.get("citations", [])
            rows.append(
                {
                    "q": q["q"],
                    "route_ok": (res.get("route") == "off_topic") == off,
                    "cited_ok": (not cited) if off else any(a in cited for a in q["articles"]),
                    "n_cited": len(cited),
                    "secs": secs,
                    "cost": sum(u["cost_usd"] for u in res.get("usage", [])),
                    "tokens": sum(u["input_tokens"] + u["output_tokens"] for u in res.get("usage", [])),
                    "llm_calls": len(res.get("usage", [])),
                    "trace": res.get("trace", []),
                }
            )
            time.sleep(1.5)
        lat = sorted(r["secs"] for r in rows)
        on = [r for r, q in zip(rows, qs, strict=True) if not q.get("off_topic")]
        summary = {
            "routing_accuracy": statistics.mean(r["route_ok"] for r in rows),
            "citation_accuracy": statistics.mean(r["cited_ok"] for r in on),
            "avg_articles_cited": statistics.mean(r["n_cited"] for r in on),
            "latency_p50_s": statistics.median(lat),
            "latency_p95_s": lat[int(0.95 * (len(lat) - 1))],
            "cost_per_query_usd": statistics.mean(r["cost"] for r in rows),
            "tokens_per_query": statistics.mean(r["tokens"] for r in rows),
            "llm_calls_per_query": statistics.mean(r["llm_calls"] for r in rows),
            "rewrites_triggered": sum("rewrite" in r["trace"] for r in rows),
            "regenerations_triggered": sum(r["trace"].count("generate") > 1 for r in rows),
        }
        out[name] = {"summary": summary, "rows": rows}
        print(name, json.dumps(summary, indent=1))
    return out


def write_report(settings: Settings, retrieval: dict, pipeline: dict | None, n: int) -> None:
    lines = [
        "# Evaluation results",
        "",
        f"{n} questions ({n - 4} GDPR questions with a known correct article, 4 off-topic). "
        f"Models: router/grader `{settings.router_model}`, answer `{settings.answer_model}`. "
        f"top_k = {settings.top_k}. A second retrieval set (`hard.jsonl`, 12 questions) uses "
        "article numbers, abbreviations (DPIA, SCCs) and informal wording.",
        "",
        "## Retrieval",
        "",
        "| Method | Hit@k | MRR |",
        "|---|---|---|",
    ]
    for mode, m in retrieval.items():
        lines.append(f"| {mode} | {m['hit@k']:.0%} | {m['mrr']:.2f} |")
    if pipeline:
        keys = [
            ("routing_accuracy", "Routing accuracy", "{:.0%}"),
            ("citation_accuracy", "Cites the correct article", "{:.0%}"),
            ("avg_articles_cited", "Articles cited per answer", "{:.1f}"),
            ("latency_p50_s", "Latency p50 (s)", "{:.1f}"),
            ("latency_p95_s", "Latency p95 (s)", "{:.1f}"),
            ("cost_per_query_usd", "Cost per query (USD)", "${:.5f}"),
            ("tokens_per_query", "Tokens per query", "{:.0f}"),
            ("llm_calls_per_query", "LLM calls per query", "{:.1f}"),
            ("rewrites_triggered", "Query rewrites triggered", "{}"),
            ("regenerations_triggered", "Answers regenerated by citation check", "{}"),
        ]
        lines += [
            "",
            "## End to end: naive RAG vs agentic (LangGraph)",
            "",
            "| Metric | Naive RAG | Agentic |",
            "|---|---|---|",
        ]
        for k, label, fmt in keys:
            a, b = pipeline["naive"]["summary"][k], pipeline["agentic"]["summary"][k]
            lines.append(f"| {label} | {fmt.format(a)} | {fmt.format(b)} |")
    (HERE / "results.md").write_text("\n".join(lines) + "\n")
    (HERE / "results.json").write_text(json.dumps({"retrieval": retrieval, "pipeline": pipeline}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-e2e", action="store_true")
    args = ap.parse_args()
    settings = Settings()
    qs = load_questions()
    embedder = CachedEmbedder(make_embedder(settings))
    retrieval = eval_retrieval(settings, embedder, [q for q in qs if not q.get("off_topic")])
    print("hard set (article numbers, abbreviations, slang):")
    hard = eval_retrieval(settings, embedder, load_questions("hard.jsonl"))
    retrieval = {
        **{f"{k} (base)": v for k, v in retrieval.items()},
        **{f"{k} (hard)": v for k, v in hard.items()},
    }
    pipeline = None if args.skip_e2e else eval_pipeline(settings, embedder, qs)
    write_report(settings, retrieval, pipeline, len(qs))


if __name__ == "__main__":
    main()
