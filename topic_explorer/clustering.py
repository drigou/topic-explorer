from __future__ import annotations

from collections import Counter, defaultdict
import math
from statistics import mean
from typing import Iterable
from uuid import uuid4

from .models import ClusterResult, ClusterSummary


STOP_WORDS = {
    "the", "and", "for", "with", "that", "from", "this", "have", "will", "about",
    "into", "their", "they", "been", "were", "said", "after", "over", "more",
    "than", "also", "but", "not", "are", "was", "its", "while", "into", "may",
    "new", "news", "has", "had", "his", "her", "she", "him", "our", "out",
    "who", "when", "what", "where", "why", "how", "can", "could", "would",
}


def cosine_similarity(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


def cosine_distance(left: list[float], right: list[float]) -> float:
    return 1.0 - cosine_similarity(left, right)


def cluster_articles(
    articles: list[dict],
    embeddings: list[dict],
    provider: str,
    model: str,
    similarity_threshold: float = 0.78,
    min_samples: int = 2,
) -> tuple[ClusterResult, list[dict]]:
    article_by_id = {item["id"]: item for item in articles}
    vectors = {item["article_id"]: item["vector"] for item in embeddings}
    ordered_ids = [item["article_id"] for item in embeddings if item["article_id"] in article_by_id]
    if not ordered_ids:
        result = ClusterResult(
            run_id=str(uuid4()),
            provider=provider,
            model=model,
            strategy="dbscan-cosine",
            params={"similarity_threshold": similarity_threshold, "min_samples": min_samples},
            article_count=0,
            cluster_count=0,
            noise_count=0,
            summaries=[],
        )
        return result, []

    eps = 1.0 - similarity_threshold
    labels = _dbscan(ordered_ids, vectors, eps=eps, min_samples=min_samples)
    cluster_ids = sorted({label for label in labels if label >= 0})
    clusters: list[ClusterSummary] = []
    members: list[dict] = []
    run_id = str(uuid4())

    for cluster_id in cluster_ids:
        cluster_members = [article_id for article_id, label in zip(ordered_ids, labels) if label == cluster_id]
        vectors_in_cluster = [vectors[article_id] for article_id in cluster_members]
        centroid = _centroid(vectors_in_cluster)
        ranked_members = sorted(
            (
                {
                    "article_id": article_id,
                    "cluster_id": cluster_id,
                    "distance": cosine_distance(vectors[article_id], centroid),
                    "rank": rank,
                }
                for rank, article_id in enumerate(cluster_members, start=1)
            ),
            key=lambda item: (item["distance"], item["rank"]),
        )
        members.extend(ranked_members)
        top_terms = _top_terms(article_by_id[article_id] for article_id in cluster_members)
        exemplar = min(cluster_members, key=lambda article_id: cosine_distance(vectors[article_id], centroid))
        label = ", ".join(top_terms[:3]) if top_terms else f"Cluster {cluster_id + 1}"
        summary = _build_summary(cluster_members, article_by_id, top_terms)
        clusters.append(
            ClusterSummary(
                cluster_id=cluster_id,
                label=label,
                size=len(cluster_members),
                exemplar_article_id=exemplar,
                summary=summary,
                top_terms=top_terms[:8],
            )
        )

    noise_count = sum(1 for label in labels if label < 0)
    result = ClusterResult(
        run_id=run_id,
        provider=provider,
        model=model,
        strategy="dbscan-cosine",
        params={"similarity_threshold": similarity_threshold, "min_samples": min_samples},
        article_count=len(ordered_ids),
        cluster_count=len(clusters),
        noise_count=noise_count,
        summaries=clusters,
    )
    return result, members


def _dbscan(ordered_ids: list[str], vectors: dict[str, list[float]], eps: float, min_samples: int) -> list[int]:
    labels = [-99] * len(ordered_ids)
    visited = set()
    cluster_id = 0

    def neighbors(index: int) -> list[int]:
        current = ordered_ids[index]
        return [
            other_index
            for other_index, other_id in enumerate(ordered_ids)
            if cosine_distance(vectors[current], vectors[other_id]) <= eps
        ]

    for index in range(len(ordered_ids)):
        if index in visited:
            continue
        visited.add(index)
        region = neighbors(index)
        if len(region) < min_samples:
            labels[index] = -1
            continue
        labels[index] = cluster_id
        seeds = [item for item in region if item != index]
        while seeds:
            point = seeds.pop()
            if point not in visited:
                visited.add(point)
                point_region = neighbors(point)
                if len(point_region) >= min_samples:
                    for candidate in point_region:
                        if candidate not in seeds:
                            seeds.append(candidate)
            if labels[point] in (-99, -1):
                labels[point] = cluster_id
        cluster_id += 1

    return labels


def _centroid(vectors: Iterable[list[float]]) -> list[float]:
    vectors = list(vectors)
    if not vectors:
        return []
    dimensions = len(vectors[0])
    centroid = [0.0] * dimensions
    for vector in vectors:
        for index, value in enumerate(vector):
            centroid[index] += value
    count = float(len(vectors))
    centroid = [value / count for value in centroid]
    norm = math.sqrt(sum(value * value for value in centroid))
    if not norm:
        return centroid
    return [value / norm for value in centroid]


def _tokenize(text: str) -> list[str]:
    token = []
    tokens = []
    for char in text.lower():
        if char.isalnum():
            token.append(char)
        elif token:
            candidate = "".join(token)
            if len(candidate) > 2 and candidate not in STOP_WORDS:
                tokens.append(candidate)
            token = []
    if token:
        candidate = "".join(token)
        if len(candidate) > 2 and candidate not in STOP_WORDS:
            tokens.append(candidate)
    return tokens


def _top_terms(article_rows: Iterable[dict]) -> list[str]:
    counts: Counter[str] = Counter()
    for article in article_rows:
        counts.update(_tokenize(article["title"]))
        counts.update(_tokenize(article["body"]))
    return [term for term, _ in counts.most_common(10)]


def _build_summary(cluster_members: list[str], articles: dict[str, dict], top_terms: list[str]) -> str:
    if not cluster_members:
        return "No articles in cluster."
    titles = [articles[article_id]["title"] for article_id in cluster_members[:3]]
    lead = "; ".join(titles)
    focus = ", ".join(top_terms[:5]) if top_terms else "mixed news coverage"
    return f"{lead}. Key terms: {focus}."

