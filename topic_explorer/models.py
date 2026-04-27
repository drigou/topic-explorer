from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
import hashlib
import json
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def stable_content_hash(title: str, body: str, published_at: str | None, source: str | None, url: str | None) -> str:
    payload = "\n".join([title.strip().lower(), body.strip().lower(), published_at or "", source or "", url or ""])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(slots=True)
class Article:
    id: str
    title: str
    body: str
    published_at: str | None = None
    source: str | None = None
    url: str | None = None
    language: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)
    content_hash: str = ""

    def to_row(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["raw"] = json.dumps(self.raw, sort_keys=True)
        return payload


@dataclass(slots=True)
class EmbeddingRecord:
    article_id: str
    provider: str
    model: str
    dimensions: int
    vector: list[float]
    updated_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class ClusterSummary:
    cluster_id: int
    label: str
    size: int
    exemplar_article_id: str | None
    summary: str
    top_terms: list[str]


@dataclass(slots=True)
class ClusterResult:
    run_id: str
    provider: str
    model: str
    strategy: str
    params: dict[str, Any]
    article_count: int
    cluster_count: int
    noise_count: int
    summaries: list[ClusterSummary]

