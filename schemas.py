"""Strict Pydantic request and response schemas for Sports Scout AI."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class QueryPlan(BaseModel):
    """Structured routing plan produced by the first LangGraph node."""

    sport: Literal["NBA", "NFL", "UFC", "ALL"] = Field(
        description="Primary sport detected in the question, or ALL if unspecified."
    )
    search_query: str = Field(
        description="Clean semantic search query for the pgvector news/injury store."
    )
    players_to_check: list[str] = Field(
        default_factory=list,
        description="Specific athlete names mentioned (max 3) to look up live stats for.",
    )
    needs_live_stats: bool = Field(
        description="True if recent box scores, averages, or fight record help answer the question."
    )


class Citation(BaseModel):
    title: str
    url: str
    doc_type: str = Field(description="injury, news, or live_stats")


class InjuryFlag(BaseModel):
    player: str
    team: str = ""
    status: str = Field(description="e.g., Out, Questionable, Doubtful, Probable, Active, Unknown")
    detail: str


class ScoutBrief(BaseModel):
    """Final grounded scouting report returned by the LangGraph workflow."""

    verdict: str = Field(
        description="Concise 1-3 sentence grounded answer based strictly on retrieved sources."
    )
    has_sufficient_evidence: bool = Field(
        description="False if no relevant verified injury/news/stat record was found for the subject."
    )
    confidence: Literal["HIGH", "MEDIUM", "LOW", "INSUFFICIENT_DATA"]
    injury_flags: list[InjuryFlag] = Field(default_factory=list)
    key_stats: list[str] = Field(
        default_factory=list,
        description="Bullet points of verified live stats or recent form, if fetched.",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Only exact URLs present in the provided tool context.",
    )


class ScoutRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=400)
    sport: Literal["NBA", "NFL", "UFC", "ALL"] | None = None


class ScoutAPIResponse(BaseModel):
    question: str
    plan: QueryPlan
    brief: ScoutBrief
    tools_used: list[str]
    retrieved_docs_count: int
    latency_ms: int