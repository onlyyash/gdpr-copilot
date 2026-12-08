# GDPR Copilot

An **agentic RAG** assistant that answers questions about the GDPR (EU Regulation 2016/679) with article citations. Built with **LangGraph**, retrieval from a **Qdrant** vector database (with optional BM25 hybrid search), Gemini models, **FastAPI** and Docker, and measured with an evaluation suite that compares retrieval methods and pipelines on accuracy, latency and cost.

[![CI](https://github.com/onlyyash/gdpr-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/onlyyash/gdpr-copilot/actions/workflows/ci.yml)

**Live demo:** https://gdpr-copilot.onrender.com · **API docs:** https://gdpr-copilot.onrender.com/docs (free server: first request after idle takes ~30 s)

> General information from the official legal text, not legal advice.

## How it works

```mermaid
flowchart LR
    Q([Question]) --> R{route}
    R -- off topic --> X([polite refusal])
    R -- GDPR --> S[retrieve<br/>Qdrant vector search]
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
| **retrieve** | Qdrant cosine search on Gemini embeddings; articles named in the question ("Art. 28") are pinned first. BM25 and hybrid (reciprocal rank fusion) modes are available | Chosen by evaluation: vector search ranked best (see below) |
| **grade** | LLM keeps only passages that actually answer the question | Less noise in the prompt, fewer tokens, better citations |
| **rewrite** | If nothing is relevant, rewrites the question in the regulation's own terms and searches again (corrective RAG) | Users rarely use legal vocabulary |
| **generate** | Structured output (Pydantic): answer + cited article numbers | Machine-checkable citations |
| **verify** | Deterministic guardrail: every cited article must be in the retrieved context, otherwise regenerate with feedback | Catches hallucinated citations |

Every LLM call records model, input/output tokens and **cost in USD**, returned by the API and shown in the UI. Each step can use a different model (**per-step model routing**), and every call has a **model fallback chain** for provider outages and rate limits.

## Evaluation

`evals/questions.jsonl` has 38 questions: 34 GDPR questions, each labelled with the article that answers it, plus 4 off-topic questions. `evals/run.py` measures:

- **Retrieval:** hit@k and MRR for BM25 vs vector vs hybrid search.
- **End to end:** naive RAG (retrieve → generate) vs the agentic graph, on routing accuracy, whether the answer cites the correct article, latency (p50/p95), tokens, LLM calls and cost per query.

Latest results ([evals/results.md](evals/results.md)):

| | Naive RAG | Agentic (LangGraph) |
|---|---|---|
| Routing accuracy (38 questions) | 100% | 100% |
| Cites the correct article (34 questions) | 100% | 100% |
| Latency p50 / p95 | 1.9 s / 2.3 s | 2.8 s / 3.5 s |
| Cost per query | $0.00066 | $0.00083 |

| Retrieval (top 6) | Base set: hit@k / MRR | Hard set: hit@k / MRR |
|---|---|---|
| BM25 | 79% / 0.61 | 67% / 0.52 |
| **Vector (Qdrant)** | **100% / 1.00** | **100% / 0.86** |
| Hybrid (RRF) | 100% / 0.83 | 100% / 0.77 |

**Decisions from the data:** hybrid search was my starting assumption, but on legal text BM25 is pulled around by words that appear everywhere ("controller", "processing") and lowered ranking quality, so vector search became the default and exact article references are handled by a pin rule instead. On this question set the agentic graph matches naive RAG on accuracy while adding off-topic refusal, a rewrite loop for vague questions and a citation guardrail, for ~0.9 s and ~$0.0002 extra per query.

## Project layout

```
src/gdpr_copilot/
  ingest.py      parse the EUR-Lex HTML into article-level chunks, build embeddings
  retriever.py   Qdrant vector search, BM25 and hybrid (RRF) modes, article pinning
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
