from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

from topic_explorer.models import Article, EmbeddingRecord, stable_content_hash
from topic_explorer.storage import Storage


class StorageTests(unittest.TestCase):
    def test_storage_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "topic.sqlite3"
            storage = Storage(path)
            storage.init_db()
            article = Article(
                id="1",
                title="Example",
                body="Body text",
                content_hash=stable_content_hash("Example", "Body text", None, None, None),
            )
            inserted, skipped = storage.upsert_articles([article])
            self.assertEqual((inserted, skipped), (1, 0))
            storage.upsert_embedding(EmbeddingRecord(article_id="1", provider="hashing", model="hashing-256", dimensions=3, vector=[1.0, 0.0, 0.0]))
            self.assertEqual(len(storage.list_articles()), 1)
            self.assertEqual(len(storage.list_embeddings()), 1)


if __name__ == "__main__":
    unittest.main()

