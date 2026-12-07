# GDPR Copilot

An **agentic RAG** assistant that answers questions about the GDPR (EU Regulation 2016/679) with article citations. Built with **LangGraph**, hybrid search (**Qdrant** vector database + **BM25**), Gemini models, **FastAPI** and Docker, and measured with an evaluation suite that compares retrieval methods and pipelines on accuracy, latency and cost.

[![CI](https://github.com/onlyyash/gdpr-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/onlyyash/gdpr-copilot/actions/workflows/ci.yml)

**Live demo:** _coming soon_ · **API docs:** `/docs`

> General information from the official legal text, not legal advice.

## How it works

```mermaid
flowchart LR
    Q([Question]) --> R{route}
    R -- off topic --> X([polite refusal])
    R -- GDPR --> S[retrieve<br/>Qdrant + BM25, RRF]
    S --> G{grade<br/>relevant passages?}
    G -- none --> W[rewrite query<br/>in legal terms] --> S
    G -- none after retry --> N([no answer found])
    G -- yes --> A[generate<br/>answer + cited articles]
    A --> V{verify<br/>citations in context?}
    V -- invalid --> A
    V -- ok --> F([answer + citations])
```

| Step | What it does | Why |
|---|---|---|
| **route** | Cheap model classifies GDPR vs off-topic | Avoids paying for retrieval and generation on junk input |
| **retrieve** | Hybrid search: Qdrant cosine search on Gemini embeddings + BM25, fused with reciprocal rank fusion | Vectors catch paraphrases ("wipe my data"), BM25 catches exact legal terms ("Article 28", "processor") |
| **grade** | LLM keeps only passages that actually answer the question | Less noise in the prompt, fewer tokens, better citations |
| **rewrite** | If nothing is relevant, rewrites the question in the regulation's own terms and searches again (corrective RAG) | Users rarely use legal vocabulary |
| **generate** | Structured output (Pydantic): answer + cited article numbers | Machine-checkable citations |
| **verify** | Deterministic guardrail: every cited article must be in the retrieved context, otherwise regenerate with feedback | Catches hallucinated citations |

Every LLM call records model, input/output tokens and **cost in USD**, returned by the API and shown in the UI. Each step can use a different model (**per-step model routing**), and every call has a **model fallback chain** for provider outages and rate limits.

## Evaluation

`evals/questions.jsonl` has 38 questions: 34 GDPR questions, each labelled with the article that answers it, plus 4 off-topic questions. `evals/run.py` measures:

- **Retrieval:** hit@k and MRR for BM25 vs vector vs hybrid search.
- **End to end:** naive RAG (retrieve → generate) vs the agentic graph, on routing accuracy, whether the answer cites the correct article, latency (p50/p95), tokens, LLM calls and cost per query.

See [evals/results.md](evals/results.md) for the latest numbers.

## Project layout

```
src/gdpr_copilot/
  ingest.py      parse the EUR-Lex HTML into article-level chunks, build embeddings
  retriever.py   Qdrant + BM25 hybrid search with reciprocal rank fusion
  llm.py         structured LLM calls with fallbacks, token and cost tracking
  graph.py       the LangGraph state machine
  api.py         FastAPI service (/ask, /health), rate limiting, static UI
evals/           evaluation set and runner
tests/           pytest suite with scripted fake LLMs (no API key needed)
```

## Run locally

```bash
cp .env.example .env              # add your Gemini API key
uv sync
uv run uvicorn gdpr_copilot.api:app --reload   # http://localhost:8000
uv run pytest                      # tests use fakes, no key needed
uv run python evals/run.py         # needs a key
uv run python -m gdpr_copilot.ingest   # rebuild chunks + embeddings from data/gdpr.html
```

Or with Docker: `docker build -t gdpr-copilot . && docker run -p 8000:8000 --env-file .env gdpr-copilot`

## Engineering

- Typed end to end: Pydantic models for LLM outputs and API, `mypy --strict`, `ruff`.
- Tests cover every graph path (happy path, off-topic, rewrite loop, give-up, citation regeneration, naive mode), retrieval, parsing and the API, using scripted fake models.
- GitHub Actions CI: lint, type check, tests, Docker build and container smoke test.
- Per-client rate limiting to protect the shared API key on the public demo.
- Deployable to Render with the included `render.yaml`.

## Data

GDPR text from [EUR-Lex](https://eur-lex.europa.eu/eli/reg/2016/679/oj) (© European Union, reuse authorised under Commission Decision 2011/833/EU).
