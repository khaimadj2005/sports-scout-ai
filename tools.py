"""Agent tools: pgvector semantic search and live ESPN player stats lookup."""

from __future__ import annotations

import re
from typing import Any

import requests

from db import semantic_search

HEADERS = {"User-Agent": "Mozilla/5.0"}

SPORT_PATHS = {
    "NBA": ("basketball", "nba"),
    "NFL": ("football", "nfl"),
    "UFC": ("mma", "ufc"),
}


def search_scout_knowledge(
    query: str,
    sport: str | None = None,
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Queries PostgreSQL + pgvector for relevant live news and injury reports."""
    sp = None if (not sport or sport.upper() == "ALL") else sport.upper()
    try:
        rows = semantic_search(query=query, sport=sp, limit=limit, min_similarity=0.22)
        return [
            {
                "sport": r["sport"],
                "doc_type": r["doc_type"],
                "team": r["team"],
                "player": r["player"],
                "title": r["title"],
                "content": r["content"],
                "source_url": r["source_url"],
                "published_at": r["published_at"],
                "similarity": float(r["similarity"]),
            }
            for r in rows
        ]
    except Exception as exc:
        return [{"error": f"Vector search failed: {exc}"}]


def fetch_live_espn_stats(player_name: str, sport: str = "NBA") -> dict[str, Any]:
    """Looks up an athlete on ESPN and returns live profile + recent season summary."""
    sp_key = sport.upper() if sport.upper() in SPORT_PATHS else "NBA"
    sport_slug, league_slug = SPORT_PATHS[sp_key]

    try:
        search_resp = requests.get(
            "https://site.web.api.espn.com/apis/search/v2",
            params={"query": player_name, "limit": 8},
            headers=HEADERS,
            timeout=8,
        )
        search_resp.raise_for_status()
        search_data = search_resp.json()
    except Exception as exc:
        return {"player": player_name, "found": False, "error": f"ESPN search failed: {exc}"}

    athlete_id = ""
    display_name = player_name
    profile_url = ""
    subtitle = ""

    for block in search_data.get("results") or []:
        if block.get("type") != "player":
            continue
        for item in block.get("contents") or []:
            item_sport = str(item.get("sport") or "").lower()
            web_url = str((item.get("link") or {}).get("web") or "")
            uid = str(item.get("uid") or "")
            if sport_slug not in item_sport and f"/{league_slug}/" not in web_url and f"/{sport_slug}/" not in web_url:
                continue
            m = re.search(r"a:(\d+)", uid) or re.search(r"/id/(\d+)", web_url)
            if m:
                athlete_id = m.group(1)
                display_name = str(item.get("displayName") or player_name)
                profile_url = web_url or f"https://www.espn.com/{league_slug}/player/_/id/{athlete_id}"
                subtitle = str(item.get("subtitle") or sp_key)
                break
        if athlete_id:
            break

    if not athlete_id:
        return {"player": player_name, "found": False, "error": f"No live {sp_key} profile matched '{player_name}'."}

    # Fetch concise athlete overview / stats summary
    overview_url = (
        f"https://site.web.api.espn.com/apis/common/v3/sports/{sport_slug}/{league_slug}/athletes/{athlete_id}/overview"
    )
    summary_stats: list[str] = []
    try:
        ov_resp = requests.get(overview_url, headers=HEADERS, timeout=8)
        if ov_resp.ok:
            ov = ov_resp.json()
            stats_block = ov.get("statistics") or {}
            names = stats_block.get("displayNames") or stats_block.get("names") or []
            splits = stats_block.get("splits") or []
            if splits and names:
                latest_vals = splits[0].get("stats") or []
                split_name = splits[0].get("displayName") or "Current Split"
                pairs = [f"{k}: {v}" for k, v in zip(names, latest_vals)][:8]
                if pairs:
                    summary_stats.append(f"{split_name} — " + ", ".join(pairs))

            # Fallback for ESPN athlete status/record if overview stats are absent (common for MMA)
            if not summary_stats:
                ath_resp = requests.get(
                    f"https://site.web.api.espn.com/apis/common/v3/sports/{sport_slug}/{league_slug}/athletes/{athlete_id}",
                    headers=HEADERS,
                    timeout=6,
                )
                if ath_resp.ok:
                    ath = (ath_resp.json().get("athlete") or {})
                    meta = [
                        f"Status: {(ath.get('status') or {}).get('name') or 'Active'}",
                        f"Team/Org: {(ath.get('team') or {}).get('displayName') or subtitle}",
                    ]
                    if ath.get("record"):
                        meta.append(f"Record: {ath['record']}")
                    summary_stats.append(" | ".join(meta))
    except Exception as exc:
        summary_stats.append(f"Stats summary unavailable ({exc})")

    return {
        "player": display_name,
        "sport": sp_key,
        "found": True,
        "team_or_org": subtitle,
        "stats_summary": summary_stats or ["Profile found; no current-season box score splits posted yet."],
        "source_url": profile_url,
    }