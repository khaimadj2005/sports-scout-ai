"""LangGraph multi-step Sports Scout RAG & live stats agent."""

from __future__ import annotations

import json
import operator
import os
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from db import get_openai_client
from schemas import Citation, QueryPlan, ScoutBrief
from tools import fetch_live_espn_stats, search_scout_knowledge

CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")


class AgentState(TypedDict):
    question: str
    sport_hint: str | None
    plan: dict[str, Any]
    retrieved_docs: list[dict[str, Any]]
    live_stats: list[dict[str, Any]]
    tools_used: Annotated[list[str], operator.add]
    brief: dict[str, Any]


def _parse_structured(messages: list[dict[str, str]], schema: type) -> Any:
    """Calls OpenAI Structured Outputs cleanly across SDK 1.x and 2.x."""
    client = get_openai_client()
    parser = getattr(client.chat.completions, "parse", None) or client.beta.chat.completions.parse
    resp = parser(
        model=CHAT_MODEL,
        temperature=0,
        messages=messages,
        response_format=schema,
    )
    return resp.choices[0].message.parsed


def plan_node(state: AgentState) -> dict[str, Any]:
    hint = state.get("sport_hint") or "none"
    plan: QueryPlan = _parse_structured(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a sports analytics query router. Identify the sport (NBA, NFL, UFC, or ALL), "
                    "write a focused semantic search query for injury/news lookup, extract up to 3 player "
                    "names if mentioned, and decide if live ESPN stats would help answer the question."
                ),
            },
            {
                "role": "user",
                "content": f"Sport hint: {hint}\nQuestion: {state['question']}",
            },
        ],
        schema=QueryPlan,
    )
    if state.get("sport_hint") and state["sport_hint"] != "ALL":
        plan.sport = state["sport_hint"]
    return {"plan": plan.model_dump(), "tools_used": ["plan_query"]}


def retrieve_news_node(state: AgentState) -> dict[str, Any]:
    plan = state["plan"]
    docs = search_scout_knowledge(
        query=plan["search_query"],
        sport=plan["sport"],
        limit=6,
    )
    return {"retrieved_docs": docs, "tools_used": ["pgvector_semantic_search"]}


def route_after_retrieval(state: AgentState) -> str:
    plan = state["plan"]
    if plan.get("needs_live_stats") and plan.get("players_to_check"):
        return "fetch_stats"
    return "synthesize"


def fetch_stats_node(state: AgentState) -> dict[str, Any]:
    plan = state["plan"]
    sport = plan["sport"] if plan["sport"] != "ALL" else "NBA"
    results = [
        fetch_live_espn_stats(player_name=p, sport=sport)
        for p in (plan.get("players_to_check") or [])[:3]
    ]
    return {"live_stats": results, "tools_used": ["espn_live_stats"]}


def synthesize_node(state: AgentState) -> dict[str, Any]:
    docs = state.get("retrieved_docs") or []
    stats = state.get("live_stats") or []

    allowed_urls: set[str] = set()
    for d in docs:
        if d.get("source_url"):
            allowed_urls.add(str(d["source_url"]))
    for s in stats:
        if s.get("source_url"):
            allowed_urls.add(str(s["source_url"]))

    context_blob = json.dumps(
        {"news_and_injury_docs": docs, "live_espn_stats": stats},
        indent=2,
    )

    brief: ScoutBrief = _parse_structured(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are Sports Scout AI, a strict, evidence-only sports research assistant.\n"
                    "RULES:\n"
                    "1. Use ONLY facts explicitly present in the provided JSON context.\n"
                    "2. NEVER invent injuries, minutes restrictions, stats, or URLs.\n"
                    "3. If the user asks about a player/team and no relevant injury/news document exists "
                    "in the context, set has_sufficient_evidence=false and confidence='INSUFFICIENT_DATA', "
                    "and clearly state that no verified report was found in the current database.\n"
                    "4. Every citation URL MUST match an exact source_url from the context."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {state['question']}\n\nVerified Tool Context:\n{context_blob}",
            },
        ],
        schema=ScoutBrief,
    )

    # Deterministic citation guardrail: drop any URL not returned by tools
    verified_citations: list[Citation] = [
        c for c in brief.citations if c.url in allowed_urls
    ]
    brief.citations = verified_citations
    if not docs and not any(s.get("found") for s in stats):
        brief.has_sufficient_evidence = False
        brief.confidence = "INSUFFICIENT_DATA"

    return {"brief": brief.model_dump(), "tools_used": ["synthesize_grounded_brief"]}


def _build_graph():
    builder = StateGraph(AgentState)
    builder.add_node("plan", plan_node)
    builder.add_node("retrieve_news", retrieve_news_node)
    builder.add_node("fetch_stats", fetch_stats_node)
    builder.add_node("synthesize", synthesize_node)

    builder.add_edge(START, "plan")
    builder.add_edge("plan", "retrieve_news")
    builder.add_conditional_edges(
        "retrieve_news",
        route_after_retrieval,
        {"fetch_stats": "fetch_stats", "synthesize": "synthesize"},
    )
    builder.add_edge("fetch_stats", "synthesize")
    builder.add_edge("synthesize", END)
    return builder.compile()


SCOUT_GRAPH = _build_graph()


def run_scout_agent(question: str, sport: str | None = None) -> dict[str, Any]:
    """Executes the compiled LangGraph workflow with a recursion safety limit."""
    return SCOUT_GRAPH.invoke(
        {
            "question": question,
            "sport_hint": sport,
            "plan": {},
            "retrieved_docs": [],
            "live_stats": [],
            "tools_used": [],
            "brief": {},
        },
        config={"recursion_limit": 10},
    )