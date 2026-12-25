"""Ingestion worker: fetches live ESPN NBA/NFL/UFC news and injury reports into pgvector."""

from __future__ import annotations

import hashlib
from typing import Any

import requests

from db import init_db, upsert_documents

HEADERS = {"User-Agent": "Mozilla/5.0"}

NEWS_FEEDS = {
    "NBA": "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/news?limit=25",
    "NFL": "https://site.api.espn.com/apis/site/v2/sports/football/nfl/news?limit=25",
    "UFC": "https://site.api.espn.com/apis/site/v2/sports/mma/ufc/news?limit=25",
}

INJURY_FEEDS = {
    "NBA": "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries",
    "NFL": "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries",
}


def _make_hash(*parts: str) -> str:
    raw = "|".join(str(p or "").strip() for p in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _get_json(url: str) -> dict[str, Any]:
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        if r.ok:
            return r.json()
    except Exception as exc:
        print(f"Warning: failed fetching {url}: {exc}")
    return {}


def fetch_news_docs() -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    for sport, url in NEWS_FEEDS.items():
        data = _get_json(url)
        for art in data.get("articles") or []:
            headline = str(art.get("headline") or "").strip()
            desc = str(art.get("description") or "").strip()
            link = str(((art.get("links") or {}).get("web") or {}).get("href") or url)
            pub = str(art.get("published") or "")
            if not headline:
                continue
            content = f"[{sport} NEWS] {headline}. {desc}".strip()
            docs.append(
                {
                    "doc_hash": _make_hash("news", sport, link, headline),
                    "sport": sport,
                    "doc_type": "news",
                    "team": "",
                    "player": "",
                    "title": headline,
                    "content": content,
                    "source_url": link,
                    "published_at": pub,
                }
            )
    return docs


def fetch_injury_docs(max_per_sport: int = 120) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    for sport, url in INJURY_FEEDS.items():
        data = _get_json(url)
        count = 0
        for team_block in data.get("injuries") or []:
            team_name = str(team_block.get("displayName") or "").strip()
            for inj in team_block.get("injuries") or []:
                if count >= max_per_sport:
                    break
                ath = inj.get("athlete") or {}
                player = str(ath.get("displayName") or "").strip()
                status = str(inj.get("status") or "Listed").strip()
                comment = str(
                    inj.get("longComment")
                    or inj.get("shortComment")
                    or f"{player} is listed as {status}."
                ).strip()
                dt = str(inj.get("date") or "")
                link = str(
                    ((ath.get("links") or [{}])[0] if isinstance(ath.get("links"), list) and ath.get("links") else {}).get("href")
                    or f"https://www.espn.com/{sport.lower()}/injuries"
                )
                if not player:
                    continue
                title = f"{player} ({team_name}) — {status}"
                content = f"[{sport} INJURY REPORT] {player} ({team_name}) | Status: {status}. Details: {comment}"
                docs.append(
                    {
                        "doc_hash": _make_hash("injury", sport, team_name, player, status, dt[:10]),
                        "sport": sport,
                        "doc_type": "injury",
                        "team": team_name,
                        "player": player,
                        "title": title,
                        "content": content,
                        "source_url": link,
                        "published_at": dt,
                    }
                )
                count += 1
    return docs


def run_ingestion() -> None:
    print("1. Initializing PostgreSQL + pgvector schema...")
    init_db()

    print("2. Pulling live ESPN news & injury reports...")
    docs = fetch_news_docs() + fetch_injury_docs()
    print(f"   Collected {len(docs)} documents. Generating embeddings & upserting...")

    # Batch in groups of 50 to keep OpenAI embedding calls fast and clean
    total = 0
    for i in range(0, len(docs), 50):
        total += upsert_documents(docs[i : i + 50])

    print(f"Done! Upserted {total} searchable sports documents into PostgreSQL.")


if __name__ == "__main__":
    run_ingestion()