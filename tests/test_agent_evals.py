"""Deterministic unit, routing, API, and hallucination-guardrail tests for CI."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import agent
import app as api_module
from schemas import Citation, InjuryFlag, QueryPlan, ScoutBrief, ScoutRequest


def test_route_after_retrieval_calls_stats_for_named_player():
    state = {
        "plan": {
            "sport": "NBA",
            "search_query": "LeBron James injury",
            "players_to_check": ["LeBron James"],
            "needs_live_stats": True,
        }
    }
    assert agent.route_after_retrieval(state) == "fetch_stats"


def test_route_after_retrieval_skips_stats_for_general_news():
    state = {
        "plan": {
            "sport": "UFC",
            "search_query": "upcoming UFC card news",
            "players_to_check": [],
            "needs_live_stats": False,
        }
    }
    assert agent.route_after_retrieval(state) == "synthesize"


def test_citation_guardrail_strips_hallucinated_urls(monkeypatch):
    """Even if the LLM invents a fake URL, synthesize_node must deterministically remove it."""
    fake_llm_brief = ScoutBrief(
        verdict="Anthony Davis is listed as Questionable with knee soreness.",
        has_sufficient_evidence=True,
        confidence="HIGH",
        injury_flags=[
            InjuryFlag(player="Anthony Davis", team="Lakers", status="Questionable", detail="Knee soreness")
        ],
        citations=[
            Citation(title="ESPN Injury Report", url="https://www.espn.com/nba/injuries", doc_type="injury"),
            Citation(title="Invented Rumor Blog", url="https://fake-hallucinated-site.example/rumor", doc_type="news"),
        ],
    )
    monkeypatch.setattr(agent, "_parse_structured", lambda messages, schema: fake_llm_brief)

    out = agent.synthesize_node(
        {
            "question": "Is Anthony Davis playing tonight?",
            "sport_hint": "NBA",
            "plan": {},
            "retrieved_docs": [
                {
                    "title": "Anthony Davis — Questionable",
                    "content": "Listed Questionable with knee soreness.",
                    "source_url": "https://www.espn.com/nba/injuries",
                }
            ],
            "live_stats": [],
            "tools_used": [],
            "brief": {},
        }
    )

    urls = [c["url"] for c in out["brief"]["citations"]]
    assert urls == ["https://www.espn.com/nba/injuries"]
    assert out["brief"]["has_sufficient_evidence"] is True


def test_empty_context_forces_insufficient_evidence_refusal(monkeypatch):
    """If no docs or live stats exist, the guardrail must override an overconfident LLM."""
    overconfident_brief = ScoutBrief(
        verdict="Marcus Zarkov is out tonight.",
        has_sufficient_evidence=True,
        confidence="HIGH",
        citations=[Citation(title="Fake", url="https://fake.example/1", doc_type="news")],
    )
    monkeypatch.setattr(agent, "_parse_structured", lambda messages, schema: overconfident_brief)

    out = agent.synthesize_node(
        {
            "question": "Is fictional player Marcus Zarkov injured?",
            "sport_hint": "NBA",
            "plan": {},
            "retrieved_docs": [],
            "live_stats": [{"player": "Marcus Zarkov", "found": False}],
            "tools_used": [],
            "brief": {},
        }
    )

    assert out["brief"]["has_sufficient_evidence"] is False
    assert out["brief"]["confidence"] == "INSUFFICIENT_DATA"
    assert out["brief"]["citations"] == []


def test_request_schema_rejects_short_queries():
    with pytest.raises(ValidationError):
        ScoutRequest(question="hi")


def test_fastapi_endpoints_and_metrics(monkeypatch):
    client = TestClient(api_module.app)

    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200

    mocked_agent_output = {
        "plan": QueryPlan(
            sport="NBA",
            search_query="NBA injury report",
            players_to_check=[],
            needs_live_stats=False,
        ).model_dump(),
        "retrieved_docs": [{"source_url": "https://www.espn.com/nba/injuries"}],
        "tools_used": ["plan_query", "pgvector_semantic_search", "synthesize_grounded_brief"],
        "brief": ScoutBrief(
            verdict="No verified report found for fictional player.",
            has_sufficient_evidence=False,
            confidence="INSUFFICIENT_DATA",
        ).model_dump(),
    }
    monkeypatch.setattr(api_module, "run_scout_agent", lambda question, sport=None: mocked_agent_output)

    before = client.get("/metrics").json()
    res = client.post("/api/scout", json={"question": "Is Marcus Zarkov playing tonight?", "sport": "NBA"})
    assert res.status_code == 200
    body = res.json()
    assert body["brief"]["confidence"] == "INSUFFICIENT_DATA"
    assert "pgvector_semantic_search" in body["tools_used"]

    after = client.get("/metrics").json()
    assert after["total_requests"] == before["total_requests"] + 1
    assert after["insufficient_evidence_refusals"] == before["insufficient_evidence_refusals"] + 1