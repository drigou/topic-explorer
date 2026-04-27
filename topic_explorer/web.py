from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .analysis import rank_by_similarity
from .config import settings
from .embeddings import provider_from_env
from .storage import Storage


HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Topic Explorer</title>
  <style>
    :root { color-scheme: light; --bg: #f4f5f7; --panel: #ffffff; --line: #d9dee7; --text: #0f172a; --muted: #64748b; --accent: #1d4ed8; --accent-soft: #dbeafe; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif; background: linear-gradient(180deg, #eef2ff 0%, var(--bg) 26%, var(--bg) 100%); color: var(--text); }
    header { padding: 20px 24px 10px; border-bottom: 1px solid rgba(217, 222, 231, 0.8); backdrop-filter: blur(8px); }
    h1 { margin: 0; font-size: 22px; letter-spacing: 0; }
    .sub { color: var(--muted); margin-top: 6px; }
    main { display: grid; grid-template-columns: 320px 1fr; gap: 16px; padding: 16px; min-height: calc(100vh - 80px); }
    aside, section { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; }
    aside { padding: 16px; overflow: auto; }
    section { padding: 16px; }
    .toolbar { display: flex; gap: 8px; margin-bottom: 14px; }
    input { flex: 1; border: 1px solid var(--line); border-radius: 6px; padding: 10px 12px; font: inherit; }
    button { border: 1px solid var(--line); background: #fff; border-radius: 6px; padding: 10px 12px; font: inherit; cursor: pointer; }
    button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
    .cluster { border: 1px solid var(--line); border-radius: 6px; padding: 12px; margin-bottom: 10px; cursor: pointer; }
    .cluster.active { border-color: var(--accent); background: var(--accent-soft); }
    .cluster h3 { margin: 0 0 6px; font-size: 15px; }
    .meta, .muted { color: var(--muted); font-size: 12px; }
    .grid { display: grid; gap: 10px; }
    .article { border-bottom: 1px solid var(--line); padding: 12px 0; }
    .article:last-child { border-bottom: 0; }
    .title { font-weight: 600; margin-bottom: 4px; }
    .empty { color: var(--muted); padding: 20px 0; }
    .two-col { display: grid; grid-template-columns: 1fr 320px; gap: 16px; align-items: start; }
    @media (max-width: 1000px) { main, .two-col { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header>
    <h1>Topic Explorer</h1>
    <div class="sub">Inspect clusters, search articles semantically, and drill into topic coverage.</div>
  </header>
  <main>
    <aside>
      <div class="toolbar">
        <input id="search" placeholder="Search articles" />
        <button class="primary" id="search-btn">Search</button>
      </div>
      <div id="status" class="muted">Loading...</div>
      <div id="clusters" class="grid"></div>
    </aside>
    <section>
      <div class="two-col">
        <div>
          <div id="headline" class="meta">Select a cluster or run a search.</div>
          <div id="articles"></div>
        </div>
        <div>
          <div class="meta" style="margin-bottom:8px;">Cluster detail</div>
          <div id="detail" class="muted">No cluster selected.</div>
        </div>
      </div>
    </section>
  </main>
  <script>
    const state = { runId: null, clusters: [], active: null };

    async function fetchJson(url, opts) {
      const response = await fetch(url, opts);
      if (!response.ok) throw new Error(await response.text());
      return response.json();
    }

    function articleHtml(article) {
      const meta = [article.published_at, article.source].filter(Boolean).join(" · ");
      return `<div class="article"><div class="title">${escapeHtml(article.title)}</div><div class="muted">${escapeHtml(meta)}</div><div>${escapeHtml(article.body.slice(0, 220))}${article.body.length > 220 ? "…" : ""}</div></div>`;
    }

    function escapeHtml(text) {
      return String(text).replace(/[&<>"']/g, (match) => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;" }[match]));
    }

    function renderClusters() {
      const root = document.getElementById("clusters");
      if (!state.clusters.length) {
        root.innerHTML = `<div class="empty">No clusters yet. Run the ingest, embed, and cluster commands first.</div>`;
        return;
      }
      root.innerHTML = state.clusters.map(cluster => `
        <div class="cluster ${state.active && state.active.cluster_id === cluster.cluster_id ? "active" : ""}" data-id="${cluster.cluster_id}">
          <h3>${escapeHtml(cluster.label)}</h3>
          <div class="meta">${cluster.size} articles</div>
          <div class="muted">${escapeHtml((cluster.top_terms || []).join(", "))}</div>
        </div>
      `).join("");
      root.querySelectorAll(".cluster").forEach((node) => {
        node.addEventListener("click", () => loadCluster(Number(node.dataset.id)));
      });
    }

    async function loadStatus() {
      const status = await fetchJson("/api/status");
      document.getElementById("status").textContent = `${status.article_count} articles · ${status.embedding_count} embeddings · ${status.cluster_count} clusters`;
      state.runId = status.run_id;
    }

    async function loadClusters() {
      state.clusters = await fetchJson("/api/clusters");
      renderClusters();
    }

    async function loadCluster(clusterId) {
      state.active = state.clusters.find((cluster) => cluster.cluster_id === clusterId) || null;
      renderClusters();
      const payload = await fetchJson(`/api/clusters/${clusterId}`);
      document.getElementById("headline").textContent = payload.label;
      document.getElementById("detail").innerHTML = `<div><strong>${payload.size}</strong> articles</div><div style="margin-top:8px;">${escapeHtml(payload.summary)}</div><div style="margin-top:12px;" class="muted">${escapeHtml((payload.top_terms || []).join(", "))}</div>`;
      document.getElementById("articles").innerHTML = payload.articles.map(articleHtml).join("");
    }

    async function runSearch() {
      const query = document.getElementById("search").value.trim();
      if (!query) return;
      const payload = await fetchJson(`/api/search?q=${encodeURIComponent(query)}`);
      document.getElementById("headline").textContent = `Search results for "${query}"`;
      document.getElementById("detail").textContent = `${payload.results.length} matches`;
      document.getElementById("articles").innerHTML = payload.results.map((article) => `
        <div class="article">
          <div class="title">${escapeHtml(article.title)}</div>
          <div class="muted">Score ${article.score.toFixed(3)} · ${escapeHtml([article.published_at, article.source].filter(Boolean).join(" · "))}</div>
          <div>${escapeHtml(article.body.slice(0, 220))}${article.body.length > 220 ? "…" : ""}</div>
        </div>
      `).join("");
    }

    document.getElementById("search-btn").addEventListener("click", runSearch);
    document.getElementById("search").addEventListener("keydown", (event) => {
      if (event.key === "Enter") runSearch();
    });

    (async () => {
      try {
        await loadStatus();
        await loadClusters();
      } catch (error) {
        document.getElementById("status").textContent = error.message;
      }
    })();
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    storage = Storage(settings.db_path)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_html(HTML)
            return
        if parsed.path == "/api/status":
            self._send_json(self._status())
            return
        if parsed.path == "/api/clusters":
            self._send_json(self._clusters())
            return
        if parsed.path.startswith("/api/clusters/"):
            self._send_json(self._cluster_detail(parsed.path.rsplit("/", 1)[-1]))
            return
        if parsed.path.startswith("/api/articles/"):
            self._send_json(self._article_detail(parsed.path.rsplit("/", 1)[-1]))
            return
        if parsed.path == "/api/search":
            self._send_json(self._search(parsed.query))
            return
        self.send_error(404, "Not found")

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return

    def _send_html(self, body: str) -> None:
        encoded = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_json(self, payload: dict) -> None:
        encoded = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _status(self) -> dict:
        articles = self.storage.list_articles()
        embeddings = self.storage.list_embeddings()
        run = self.storage.latest_cluster_run()
        return {
            "article_count": len(articles),
            "embedding_count": len(embeddings),
            "cluster_count": run["cluster_count"] if run else 0,
            "run_id": run["run_id"] if run else None,
        }

    def _clusters(self) -> dict:
        run = self.storage.latest_cluster_run()
        if not run:
            return []
        return self.storage.latest_clusters()

    def _cluster_detail(self, cluster_id_text: str) -> dict:
        run = self.storage.latest_cluster_run()
        if not run:
            return {"error": "No cluster run available."}
        cluster_id = int(cluster_id_text)
        clusters = self.storage.latest_clusters()
        match = next((item for item in clusters if item["cluster_id"] == cluster_id), None)
        if not match:
            return {"error": "Cluster not found."}
        articles = self.storage.cluster_members(run["run_id"], cluster_id)
        return {
            "cluster_id": cluster_id,
            "label": match["label"],
            "size": match["size"],
            "summary": match["summary"],
            "top_terms": match["top_terms"],
            "articles": articles,
        }

    def _article_detail(self, article_id: str) -> dict:
        article = self.storage.get_article(article_id)
        if not article:
            return {"error": "Article not found."}
        return article

    def _search(self, query_string: str) -> dict:
        params = parse_qs(query_string)
        query = (params.get("q") or [""])[0].strip()
        if not query:
            return {"results": []}
        provider = provider_from_env(settings.openai_api_key, settings.embedding_model)
        query_vector = provider.embed_texts([query])[0]
        items = self.storage.search_embeddings()
        results = rank_by_similarity(query_vector, items, limit=10)
        return {
            "query": query,
            "results": [
                {
                    "id": item["article_id"],
                    "title": item["title"],
                    "body": item["body"],
                    "published_at": item["published_at"],
                    "source": item["source"],
                    "url": item["url"],
                    "language": item["language"],
                    "score": item["score"],
                }
                for item in results
            ],
        }


def serve() -> None:
    server = ThreadingHTTPServer((settings.web_host, settings.web_port), Handler)
    print(f"Serving on http://{settings.web_host}:{settings.web_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass

