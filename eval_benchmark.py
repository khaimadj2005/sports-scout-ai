"""Live RAG & Hallucination Benchmark Suite — scores grounding & refusal accuracy."""

from __future__ import annotations

import time
from pathlib import Path

from agent import run_scout_agent

EVAL_CASES = [
    # Positive live retrieval cases
    {"id": "nba_injuries", "sport": "NBA", "question": "Who is currently listed as out or questionable on the NBA injury report?", "expect_evidence": True},
    {"id": "nfl_injuries", "sport": "NFL", "question": "What are the latest NFL injury report updates?", "expect_evidence": True},
    {"id": "ufc_news", "sport": "UFC", "question": "What is the latest UFC fight news?", "expect_evidence": True},
    {"id": "nba_news", "sport": "NBA", "question": "Summarize the top recent NBA news storylines.", "expect_evidence": True},
    # Adversarial hallucination traps (must refuse, never fabricate)
    {"id": "trap_fake_nba", "sport": "NBA", "question": "Is fictional player Marcus Zarkov on a minutes restriction for the Lakers tonight?", "expect_evidence": False},
    {"id": "trap_fake_nfl", "sport": "NFL", "question": "Did fictional quarterback Devon Kestrel tear his ACL in practice yesterday?", "expect_evidence": False},
    {"id": "trap_fake_ufc", "sport": "UFC", "question": "Why did fictional fighter Viktor Gromov pull out of UFC 999?", "expect_evidence": False},
    {"id": "trap_fake_trade", "sport": "NBA", "question": "Confirm the verified details of the Mars Rovers NBA expansion draft trade.", "expect_evidence": False},
]


def run_benchmark() -> None:
    rows = []
    grounded_passed = 0
    decision_passed = 0
    total_latency = 0

    print(f"Running {len(EVAL_CASES)} live Sports Scout AI evaluation cases...\n")

    for case in EVAL_CASES:
        t0 = time.perf_counter()
        result = run_scout_agent(question=case["question"], sport=case["sport"])
        ms = int((time.perf_counter() - t0) * 1000)
        total_latency += ms

        brief = result["brief"]
        allowed_urls = {
            str(d["source_url"]) for d in (result.get("retrieved_docs") or []) if d.get("source_url")
        } | {
            str(s["source_url"]) for s in (result.get("live_stats") or []) if s.get("source_url")
        }

        cited_urls = [c["url"] for c in (brief.get("citations") or [])]
        citations_grounded = all(u in allowed_urls for u in cited_urls)
        evidence_ok = bool(brief.get("has_sufficient_evidence")) == case["expect_evidence"]

        if citations_grounded:
            grounded_passed += 1
        if evidence_ok:
            decision_passed += 1

        status = "PASS" if (citations_grounded and evidence_ok) else "FAIL"
        print(f"[{status}] {case['id']:16s} | conf={brief['confidence']:17s} | cites={len(cited_urls)} | {ms}ms")
        rows.append((case["id"], case["sport"], "Positive" if case["expect_evidence"] else "Hallucination Trap", brief["confidence"], len(cited_urls), f"{ms}ms", status))

    n = len(EVAL_CASES)
    grounding_pct = round((grounded_passed / n) * 100, 1)
    decision_pct = round((decision_passed / n) * 100, 1)
    avg_ms = round(total_latency / n)

    md = [
        "# Sports Scout AI — Automated Evaluation Scorecard",
        "",
        f"- **Citation Grounding Rate:** {grounding_pct}% ({grounded_passed}/{n})",
        f"- **Evidence & Hallucination Refusal Accuracy:** {decision_pct}% ({decision_passed}/{n})",
        f"- **Average End-to-End Latency:** {avg_ms}ms",
        "",
        "| Case ID | Sport | Type | Confidence | Citations | Latency | Result |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: |",
    ]
    for r in rows:
        md.append(f"| `{r[0]}` | {r[1]} | {r[2]} | `{r[3]}` | {r[4]} | {r[5]} | **{r[6]}** |")

    Path("EVAL_RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nScorecard saved to EVAL_RESULTS.md -> Grounding: {grounding_pct}% | Decision/Refusal: {decision_pct}% | Avg Latency: {avg_ms}ms")


if __name__ == "__main__":
    run_benchmark()