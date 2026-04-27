from __future__ import annotations

import unittest

from topic_explorer.clustering import cluster_articles


class ClusteringTests(unittest.TestCase):
    def test_cluster_articles_discovers_topics(self) -> None:
        articles = [
            {"id": "a", "title": "Stocks rise on inflation data", "body": "markets and rates", "published_at": None, "source": None, "url": None, "language": "en"},
            {"id": "b", "title": "Shares gain as inflation cools", "body": "stocks and markets", "published_at": None, "source": None, "url": None, "language": "en"},
            {"id": "c", "title": "Team wins championship final", "body": "sports fans celebrate", "published_at": None, "source": None, "url": None, "language": "en"},
        ]
        embeddings = [
            {"article_id": "a", "vector": [1.0, 0.0, 0.0]},
            {"article_id": "b", "vector": [0.98, 0.02, 0.0]},
            {"article_id": "c", "vector": [0.0, 1.0, 0.0]},
        ]
        result, members = cluster_articles(articles, embeddings, provider="hashing", model="hashing-256", similarity_threshold=0.8, min_samples=2)
        self.assertGreaterEqual(result.cluster_count, 1)
        self.assertTrue(members)


if __name__ == "__main__":
    unittest.main()

