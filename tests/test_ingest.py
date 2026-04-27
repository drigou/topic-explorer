from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

from topic_explorer.ingest import dedupe_articles, load_articles, normalize_article


class IngestTests(unittest.TestCase):
    def test_normalize_article_fills_missing_body(self) -> None:
        article = normalize_article({"title": "Headline only"}, "fallback-1")
        self.assertEqual(article.body, "Headline only")
        self.assertEqual(article.id, "fallback-1")

    def test_dedupe_articles(self) -> None:
        left = normalize_article({"id": "1", "title": "A", "body": "B"}, "fallback-1")
        right = normalize_article({"id": "2", "title": "A", "body": "B"}, "fallback-2")
        unique = dedupe_articles([left, right])
        self.assertEqual(len(unique), 1)

    def test_load_articles_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text('{"title":"One","body":"Two"}\n', encoding="utf-8")
            articles = load_articles(path)
            self.assertEqual(len(articles), 1)
            self.assertEqual(articles[0].title, "One")


if __name__ == "__main__":
    unittest.main()

