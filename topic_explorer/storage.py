from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json
import sqlite3
from typing import Iterable

from .models import Article, ClusterResult, ClusterSummary, EmbeddingRecord, utc_now_iso


SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS articles (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    published_at TEXT,
    source TEXT,
    url TEXT,
    language TEXT,
    raw_json TEXT NOT NULL,
    content_hash TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS embeddings (
    article_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    dimensions INTEGER NOT NULL,
    vector_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(article_id) REFERENCES articles(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS cluster_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    strategy TEXT NOT NULL,
    params_json TEXT NOT NULL,
    article_count INTEGER NOT NULL,
    cluster_count INTEGER NOT NULL,
    noise_count INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS clusters (
    run_id TEXT NOT NULL,
    cluster_id INTEGER NOT NULL,
    label TEXT NOT NULL,
    size INTEGER NOT NULL,
    exemplar_article_id TEXT,
    summary TEXT NOT NULL,
    top_terms_json TEXT NOT NULL,
    PRIMARY KEY (run_id, cluster_id),
    FOREIGN KEY(run_id) REFERENCES cluster_runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS cluster_members (
    run_id TEXT NOT NULL,
    cluster_id INTEGER NOT NULL,
    article_id TEXT NOT NULL,
    distance REAL NOT NULL,
    rank INTEGER NOT NULL,
    PRIMARY KEY (run_id, article_id),
    FOREIGN KEY(run_id) REFERENCES cluster_runs(run_id) ON DELETE CASCADE,
    FOREIGN KEY(article_id) REFERENCES articles(id) ON DELETE CASCADE
);
"""


class Storage:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA)
            conn.commit()

    def reset(self) -> None:
        if self.path.exists():
            self.path.unlink()
        self.init_db()

    def upsert_articles(self, articles: Iterable[Article]) -> tuple[int, int]:
        inserted = 0
        skipped = 0
        with self.connect() as conn:
            for article in articles:
                try:
                    conn.execute(
                        """
                        INSERT INTO articles (
                            id, title, body, published_at, source, url, language,
                            raw_json, content_hash, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            article.id,
                            article.title,
                            article.body,
                            article.published_at,
                            article.source,
                            article.url,
                            article.language,
                            json.dumps(article.raw, sort_keys=True),
                            article.content_hash,
                            utc_now_iso(),
                        ),
                    )
                    inserted += 1
                except sqlite3.IntegrityError:
                    skipped += 1
            conn.commit()
        return inserted, skipped

    def list_articles(self, limit: int | None = None) -> list[dict]:
        query = "SELECT * FROM articles ORDER BY COALESCE(published_at, created_at) DESC, id DESC"
        params: tuple = ()
        if limit is not None:
            query += " LIMIT ?"
            params = (limit,)
        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def get_article(self, article_id: str) -> dict | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM articles WHERE id = ?", (article_id,)).fetchone()
        return dict(row) if row else None

    def upsert_embedding(self, embedding: EmbeddingRecord) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO embeddings(article_id, provider, model, dimensions, vector_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(article_id) DO UPDATE SET
                    provider = excluded.provider,
                    model = excluded.model,
                    dimensions = excluded.dimensions,
                    vector_json = excluded.vector_json,
                    updated_at = excluded.updated_at
                """,
                (
                    embedding.article_id,
                    embedding.provider,
                    embedding.model,
                    embedding.dimensions,
                    json.dumps(embedding.vector),
                    embedding.updated_at,
                ),
            )
            conn.commit()

    def list_embeddings(self) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM embeddings ORDER BY article_id").fetchall()
        items = []
        for row in rows:
            payload = dict(row)
            payload["vector"] = json.loads(payload.pop("vector_json"))
            items.append(payload)
        return items

    def get_embedding(self, article_id: str) -> dict | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM embeddings WHERE article_id = ?", (article_id,)).fetchone()
        if not row:
            return None
        payload = dict(row)
        payload["vector"] = json.loads(payload.pop("vector_json"))
        return payload

    def save_cluster_result(self, result: ClusterResult) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO cluster_runs(
                    run_id, created_at, provider, model, strategy,
                    params_json, article_count, cluster_count, noise_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.run_id,
                    utc_now_iso(),
                    result.provider,
                    result.model,
                    result.strategy,
                    json.dumps(result.params, sort_keys=True),
                    result.article_count,
                    result.cluster_count,
                    result.noise_count,
                ),
            )
            for summary in result.summaries:
                conn.execute(
                    """
                    INSERT INTO clusters(
                        run_id, cluster_id, label, size, exemplar_article_id, summary, top_terms_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        result.run_id,
                        summary.cluster_id,
                        summary.label,
                        summary.size,
                        summary.exemplar_article_id,
                        summary.summary,
                        json.dumps(summary.top_terms),
                    ),
                )
            conn.commit()

    def save_cluster_members(self, run_id: str, members: list[dict]) -> None:
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO cluster_members(run_id, cluster_id, article_id, distance, rank)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (run_id, item["cluster_id"], item["article_id"], item["distance"], item["rank"])
                    for item in members
                ],
            )
            conn.commit()

    def latest_cluster_run(self) -> dict | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM cluster_runs ORDER BY created_at DESC LIMIT 1").fetchone()
        return dict(row) if row else None

    def latest_clusters(self) -> list[dict]:
        run = self.latest_cluster_run()
        if not run:
            return []
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM clusters
                WHERE run_id = ?
                ORDER BY size DESC, cluster_id ASC
                """,
                (run["run_id"],),
            ).fetchall()
        result = []
        for row in rows:
            payload = dict(row)
            payload["top_terms"] = json.loads(payload.pop("top_terms_json"))
            result.append(payload)
        return result

    def cluster_members(self, run_id: str, cluster_id: int) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT cm.*, a.title, a.body, a.published_at, a.source, a.url, a.language
                FROM cluster_members cm
                JOIN articles a ON a.id = cm.article_id
                WHERE cm.run_id = ? AND cm.cluster_id = ?
                ORDER BY cm.rank ASC
                """,
                (run_id, cluster_id),
            ).fetchall()
        return [dict(row) for row in rows]

    def search_embeddings(self) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT e.*, a.title, a.body, a.published_at, a.source, a.url, a.language
                FROM embeddings e
                JOIN articles a ON a.id = e.article_id
                ORDER BY a.published_at DESC, a.id DESC
                """
            ).fetchall()
        results = []
        for row in rows:
            payload = dict(row)
            payload["vector"] = json.loads(payload.pop("vector_json"))
            results.append(payload)
        return results
