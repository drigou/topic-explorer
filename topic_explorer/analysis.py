from __future__ import annotations

import math


def cosine_similarity(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


def rank_by_similarity(query: list[float], items: list[dict], limit: int = 10) -> list[dict]:
    scored = []
    for item in items:
        score = cosine_similarity(query, item["vector"])
        payload = dict(item)
        payload["score"] = score
        scored.append(payload)
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:limit]

