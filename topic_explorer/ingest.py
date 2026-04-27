from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import csv
import json
from typing import Iterable, Iterator

from .models import Article, stable_content_hash


def _clean(value: object | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def normalize_article(data: dict, fallback_id: str) -> Article:
    article_id = _clean(data.get("id")) or fallback_id
    title = _clean(data.get("title")) or ""
    body = _clean(data.get("body") or data.get("content") or data.get("text")) or ""
    if not title and body:
        title = body.splitlines()[0][:120]
    if not body:
        body = title
    published_at = _clean(data.get("published_at") or data.get("publishedAt") or data.get("date"))
    source = _clean(data.get("source") or data.get("publisher"))
    url = _clean(data.get("url") or data.get("link"))
    language = _clean(data.get("language")) or "en"
    raw = dict(data)
    content_hash = stable_content_hash(title, body, published_at, source, url)
    return Article(
        id=article_id,
        title=title,
        body=body,
        published_at=published_at,
        source=source,
        url=url,
        language=language,
        raw=raw,
        content_hash=content_hash,
    )


def load_jsonl(path: Path) -> Iterator[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_csv(path: Path) -> Iterator[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        yield from reader


def load_articles(path: Path) -> list[Article]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows = load_jsonl(path)
    elif suffix == ".csv":
        rows = load_csv(path)
    else:
        raise ValueError(f"Unsupported input format: {path.suffix}")
    articles = []
    for index, row in enumerate(rows, start=1):
        articles.append(normalize_article(row, f"{path.stem}-{index}"))
    return articles


def dedupe_articles(articles: Iterable[Article]) -> list[Article]:
    seen: set[str] = set()
    unique: list[Article] = []
    for article in articles:
        if article.content_hash in seen:
            continue
        seen.add(article.content_hash)
        unique.append(article)
    return unique

