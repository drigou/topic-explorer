from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    db_path: Path = ROOT / "topic_explorer.sqlite3"
    data_dir: Path = ROOT / "data"
    openai_api_key: str | None = os.environ.get("OPENAI_API_KEY")
    embedding_model: str = os.environ.get("TOPIC_EXPLORER_EMBEDDING_MODEL", "text-embedding-3-small")
    web_host: str = os.environ.get("TOPIC_EXPLORER_HOST", "127.0.0.1")
    web_port: int = int(os.environ.get("TOPIC_EXPLORER_PORT", "8000"))
    dbscan_similarity_threshold: float = float(os.environ.get("TOPIC_EXPLORER_CLUSTER_SIMILARITY", "0.78"))
    dbscan_min_samples: int = int(os.environ.get("TOPIC_EXPLORER_MIN_SAMPLES", "2"))


settings = Settings()

