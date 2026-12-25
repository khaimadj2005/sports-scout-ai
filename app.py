"""FastAPI service for Sports Scout AI with web UI, /api/scout, /api/ingest, and /metrics."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse

from agent import run_scout_agent
from ingest import run_ingestion
from schemas import QueryPlan, ScoutAPIResponse, ScoutBrief, ScoutRequest

ROOT_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="Sports Scout AI",
    description="LangGraph multi-step RAG & live ESPN stats agent backed by PostgreSQL + pgvector.",
    version="1.0.0",
)

METRICS: dict[str, Any] = {
    "total_requests": 0,
    "insufficient_evidence_refusals": 0,
    "errors": 0,
    "total_latency_ms": 0,
}


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(ROOT_DIR / "index.html")


@app.head("/", include_in_schema=False)
def home_head() -> Response:
    return Response(status_code=200)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    reqs = METRICS["total_requests"]
    avg_ms = round(METRICS["total_latency_ms"] / reqs, 1) if reqs else 0.0
    return {
        "total_requests": reqs,
        "avg_latency_ms": avg_ms,
        "insufficient_evidence_refusals": METRICS["insufficient_evidence_refusals"],
        "errors": METRICS["errors"],
    }


@app.post("/api/ingest")
def trigger_ingest() -> dict[str, str]:
    try:
        run_ingestion()
        return {"status": "ingested"}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/scout", response_model=ScoutAPIResponse)
def scout(req: ScoutRequest) -> ScoutAPIResponse:
    t0 = time.perf_counter()
    METRICS["total_requests"] += 1
    try:
        result = run_scout_agent(question=req.question, sport=req.sport)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        METRICS["total_latency_ms"] += latency_ms

        brief = ScoutBrief(**result["brief"])
        if not brief.has_sufficient_evidence:
            METRICS["insufficient_evidence_refusals"] += 1

        return ScoutAPIResponse(
            question=req.question,
            plan=QueryPlan(**result["plan"]),
            brief=brief,
            tools_used=result["tools_used"],
            retrieved_docs_count=len(result.get("retrieved_docs") or []),
            latency_ms=latency_ms,
        )
    except Exception as exc:
        METRICS["errors"] += 1
        raise HTTPException(status_code=500, detail=str(exc)) from exc