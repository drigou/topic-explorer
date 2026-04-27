from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .clustering import cluster_articles
from .config import settings
from .embeddings import provider_from_env
from .ingest import dedupe_articles, load_articles
from .storage import Storage
from .web import serve


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="topic-explorer")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("init-db")

    ingest = subparsers.add_parser("ingest")
    ingest.add_argument("--input", required=True, type=Path)

    subparsers.add_parser("embed")
    subparsers.add_parser("cluster")
    subparsers.add_parser("serve")

    demo = subparsers.add_parser("demo")
    demo.add_argument("--input", type=Path, default=Path("samples/news_sample.jsonl"))

    return parser


def cmd_init_db(storage: Storage) -> None:
    storage.init_db()
    print(f"Initialized {storage.path}")


def cmd_ingest(storage: Storage, input_path: Path) -> None:
    storage.init_db()
    articles = dedupe_articles(load_articles(input_path))
    inserted, skipped = storage.upsert_articles(articles)
    print(f"Ingested {inserted} articles, skipped {skipped} duplicates")


def cmd_embed(storage: Storage) -> None:
    storage.init_db()
    provider = provider_from_env(settings.openai_api_key, settings.embedding_model)
    articles = storage.list_articles()
    if not articles:
        print("No articles to embed")
        return
    texts = [f"{row['title']}\n\n{row['body']}" for row in articles]
    vectors = provider.embed_texts(texts)
    for row, vector in zip(articles, vectors):
        storage.upsert_embedding(
            _embedding_record(
                article_id=row["id"],
                provider=provider.name,
                model=provider.model,
                vector=vector,
            )
        )
    print(f"Embedded {len(vectors)} articles with {provider.name}:{provider.model}")


def cmd_cluster(storage: Storage) -> None:
    storage.init_db()
    articles = storage.list_articles()
    embeddings = storage.list_embeddings()
    if not articles or not embeddings:
        print("Need articles and embeddings before clustering")
        return
    provider = provider_from_env(settings.openai_api_key, settings.embedding_model)
    similarity_threshold = settings.dbscan_similarity_threshold
    if provider.name == "hashing":
        similarity_threshold = min(similarity_threshold, 0.15)
    result, members = cluster_articles(
        articles=articles,
        embeddings=embeddings,
        provider=provider.name,
        model=provider.model,
        similarity_threshold=similarity_threshold,
        min_samples=settings.dbscan_min_samples,
    )
    storage.save_cluster_result(result)
    storage.save_cluster_members(result.run_id, members)
    print(f"Clustered {result.article_count} articles into {result.cluster_count} clusters with {result.noise_count} noise items")


def cmd_demo(storage: Storage, input_path: Path) -> None:
    storage.reset()
    print(f"Initialized {storage.path}")
    cmd_ingest(storage, input_path)
    cmd_embed(storage)
    cmd_cluster(storage)
    print("Demo pipeline complete")


def _embedding_record(article_id: str, provider: str, model: str, vector: list[float]):
    from .models import EmbeddingRecord

    return EmbeddingRecord(article_id=article_id, provider=provider, model=model, dimensions=len(vector), vector=vector)


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    storage = Storage(settings.db_path)

    if args.command == "init-db":
        cmd_init_db(storage)
    elif args.command == "ingest":
        cmd_ingest(storage, args.input)
    elif args.command == "embed":
        cmd_embed(storage)
    elif args.command == "cluster":
        cmd_cluster(storage)
    elif args.command == "serve":
        serve()
    elif args.command == "demo":
        cmd_demo(storage, args.input)
    else:
        parser.error("Unknown command")


if __name__ == "__main__":
    main()
