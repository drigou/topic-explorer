from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
import json
import math
from urllib import request, error


class EmbeddingProvider(ABC):
    name: str
    model: str

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


class OpenAIEmbeddingProvider(EmbeddingProvider):
    name = "openai"

    def __init__(self, api_key: str, model: str = "text-embedding-3-small") -> None:
        self.api_key = api_key
        self.model = model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        payload = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
        req = request.Request(
            "https://api.openai.com/v1/embeddings",
            data=payload,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with request.urlopen(req, timeout=60) as response:
                data = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenAI embedding request failed: {exc.code} {body}") from exc
        vectors = [item["embedding"] for item in data["data"]]
        if len(vectors) != len(texts):
            raise RuntimeError("OpenAI returned an unexpected number of embeddings")
        return vectors


class HashingEmbeddingProvider(EmbeddingProvider):
    name = "hashing"

    def __init__(self, model: str = "hashing-256") -> None:
        self.model = model
        self.dimensions = 256

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in _tokenize(text):
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
            bucket = int(digest[:8], 16) % self.dimensions
            sign = -1.0 if int(digest[8:9], 16) % 2 else 1.0
            vector[bucket] += sign
        return _normalize(vector)


def _tokenize(text: str) -> list[str]:
    cleaned = []
    current = []
    for char in text.lower():
        if char.isalnum():
            current.append(char)
        elif current:
            cleaned.append("".join(current))
            current = []
    if current:
        cleaned.append("".join(current))
    return cleaned


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if not norm:
        return vector
    return [value / norm for value in vector]


def provider_from_env(api_key: str | None, model: str) -> EmbeddingProvider:
    if api_key:
        return OpenAIEmbeddingProvider(api_key=api_key, model=model)
    return HashingEmbeddingProvider()

