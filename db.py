"""PostgreSQL + pgvector schema, upsert logic, and semantic retrieval."""

from __future__ import annotations

import os
from typing import Any

import psycopg
from dotenv import load_dotenv
from openai import OpenAI
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://scout:scoutpass@localhost:5432/sports_scout",
)
EMBED_MODEL = "text-embedding-3-small"
EMBED_DIMS = 1536


def get_openai_client() -> OpenAI:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENAI_API_KEY is missing from .env")
    return OpenAI(api_key=key)


def get_conn(register_vec: bool = True) -> psycopg.Connection:
    conn = psycopg.connect(DATABASE_URL, row_factory=dict_row)
    if register_vec:
        register_vector(conn)
    return conn


def init_db() -> None:
    """Enables pgvector and creates the scout_documents table + indexes."""
    with get_conn(register_vec=False) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()

    with get_conn(register_vec=True) as conn:
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS scout_documents (
                id SERIAL PRIMARY KEY,
                doc_hash TEXT UNIQUE NOT NULL,
                sport TEXT NOT NULL,
                doc_type TEXT NOT NULL,
                team TEXT DEFAULT '',
                player TEXT DEFAULT '',
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                source_url TEXT NOT NULL,
                published_at TEXT DEFAULT '',
                ingested_at TIMESTAMPTZ DEFAULT NOW(),
                embedding VECTOR({EMBED_DIMS}) NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_scout_sport
            ON scout_documents (sport);
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_scout_embedding_hnsw
            ON scout_documents
            USING hnsw (embedding vector_cosine_ops);
            """
        )
        conn.commit()


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    client = get_openai_client()
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in resp.data]


def upsert_documents(docs: list[dict[str, Any]]) -> int:
    """Embeds and upserts document chunks without creating duplicates."""
    if not docs:
        return 0

    embeddings = embed_texts([d["content"] for d in docs])
    inserted = 0

    with get_conn(register_vec=True) as conn:
        with conn.cursor() as cur:
            for doc, emb in zip(docs, embeddings):
                cur.execute(
                    """
                    INSERT INTO scout_documents (
                        doc_hash, sport, doc_type, team, player,
                        title, content, source_url, published_at, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (doc_hash) DO UPDATE SET
                        content = EXCLUDED.content,
                        published_at = EXCLUDED.published_at,
                        ingested_at = NOW(),
                        embedding = EXCLUDED.embedding;
                    """,
                    (
                        doc["doc_hash"],
                        doc["sport"],
                        doc["doc_type"],
                        doc.get("team", ""),
                        doc.get("player", ""),
                        doc["title"],
                        doc["content"],
                        doc["source_url"],
                        doc.get("published_at", ""),
                        emb,
                    ),
                )
                inserted += 1
        conn.commit()
    return inserted


def semantic_search(
    query: str,
    sport: str | None = None,
    limit: int = 5,
    min_similarity: float = 0.25,
) -> list[dict[str, Any]]:
    """Retrieves the top matching news/injury chunks with cosine similarity scores."""
    q_emb = embed_texts([query])[0]

    sql = """
        SELECT
            sport, doc_type, team, player, title, content, source_url, published_at,
            ROUND((1 - (embedding <=> %s::vector))::numeric, 3) AS similarity
        FROM scout_documents
        WHERE (%s::text IS NULL OR UPPER(sport) = UPPER(%s))
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """
    with get_conn(register_vec=True) as conn:
        rows = conn.execute(sql, (q_emb, sport, sport, q_emb, limit)).fetchall()

    return [r for r in rows if float(r["similarity"]) >= min_similarity]