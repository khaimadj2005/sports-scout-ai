# Sports Scout AI — Multi-Step RAG & Live Stats Agent
https://sports-scout-ai.onrender.com/
![CI](https://github.com/khaimadj2005/sports-scout-ai/actions/workflows/ci.yml/badge.svg)

A production-oriented AI engineering and backend service that answers pre-game NBA, NFL, and UFC scouting questions using **PostgreSQL + pgvector** semantic retrieval, **LangGraph** multi-step tool routing, **live ESPN API** player stats lookups, and deterministic hallucination guardrails.

---

## Architecture

    User Query (Web UI / POST /api/scout)
            │
            ▼
    [1. plan_query]       Structured query router (sport, search query, player entities)
            │
            ▼
    [2. retrieve_news]    Cosine similarity search over PostgreSQL + pgvector (HNSW index)
            │
            ├─── (if player named & stats helpful) ──▶ [3. fetch_espn_stats] Live ESPN API lookup
            ▼                                                    │
    [4. synthesize_brief] ◀──────────────────────────────────────┘
       • Strict Pydantic JSON schema (ScoutBrief)
       • Deterministic citation verifier (strips unverified URLs)
       • Explicit INSUFFICIENT_DATA refusal on missing evidence

---

## Evaluation & CI Guardrails

Automated deterministic tests run on every push via **GitHub Actions** (`pytest -v`), verifying graph routing, Pydantic validation, `/metrics` telemetry, URL hallucination stripping, and empty-context refusal.

Live 8-case RAG & adversarial benchmark (`python eval_benchmark.py` — full table in [EVAL_RESULTS.md](EVAL_RESULTS.md)):

| Metric | Score |
| :--- | :---: |
| **Citation Grounding Rate** | **100.0%** (8 / 8) |
| **Evidence & Hallucination Refusal Accuracy** | **100.0%** (8 / 8) |
| **Average End-to-End Latency** | **6,634 ms** |

---

## Tech Stack

- **Agent & LLM:** Python, LangGraph (`StateGraph`), OpenAI Structured Outputs (`gpt-4o-mini`, `text-embedding-3-small`)
- **Database & Retrieval:** PostgreSQL 17, `pgvector` (`HNSW` cosine index), `psycopg`
- **Backend & UI:** FastAPI, Uvicorn, Pydantic v2, Vanilla HTML/CSS/JS dark UI
- **Testing & DevOps:** `pytest`, FastAPI `TestClient`, GitHub Actions CI, Docker & Docker Compose

---

## Quick Start (Docker Compose)

**1. Create a `.env` file in the repo root:**

    OPENAI_API_KEY=your_openai_api_key
    DATABASE_URL=postgresql://scout:scoutpass@localhost:5432/sports_scout

**2. Build and launch PostgreSQL (`pgvector`) + FastAPI:**

    docker compose up --build -d

**3. Ingest live ESPN NBA/NFL/UFC news & injury reports:**

    docker compose exec api python ingest.py

**4. Open the app & docs:**
- Web UI: `http://localhost:8000`
- Interactive Swagger API Docs: `http://localhost:8000/docs`
- Observability Metrics: `http://localhost:8000/metrics`

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Dark-mode Sports Scout web interface |
| `POST` | `/api/scout` | Executes the LangGraph RAG + live stats workflow |
| `POST` | `/api/ingest` | Refreshes ESPN news & injury embeddings in `pgvector` |
| `GET` | `/metrics` | Returns request count, average latency, guardrail refusals, and errors |
| `GET` | `/health` | Container health check |

---

## Running Tests & Benchmarks Locally

    pytest -v
    python eval_benchmark.py
