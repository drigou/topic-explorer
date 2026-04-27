# Topic Explorer

Topic Explorer is a local-first news analysis base:

- ingest articles from CSV or JSONL
- embed them through OpenAI or a deterministic offline fallback
- cluster them into topics
- inspect clusters and article search results in a browser UI

## Quick start

```bash
python -m topic_explorer.cli init-db
python -m topic_explorer.cli ingest --input samples/news_sample.jsonl
python -m topic_explorer.cli embed
python -m topic_explorer.cli cluster
python -m topic_explorer.cli serve
```

Open `http://127.0.0.1:8000` in a browser.

## OpenAI embeddings

Set `OPENAI_API_KEY` to use the hosted embedding provider. Without it, the app uses a deterministic offline fallback so the rest of the workflow still runs.

