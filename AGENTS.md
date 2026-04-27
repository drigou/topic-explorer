# Topic Explorer Agent Guide

This file gives coding agents the minimum project context and workflow rules they should follow when working in this repository.

## Project Overview

Topic Explorer is a local-first news analysis tool. The current base includes:

- article ingestion from CSV and JSONL
- embedding through OpenAI or a deterministic offline fallback
- batch clustering into topics
- a small browser UI for browsing clusters and searching articles
- SQLite persistence for articles, embeddings, and cluster runs

## Core Components

- `topic_explorer/cli.py`: command-line entrypoint for init, ingest, embed, cluster, demo, and serve
- `topic_explorer/web.py`: HTTP server and browser UI
- `topic_explorer/storage.py`: SQLite schema and persistence helpers
- `topic_explorer/ingest.py`: input loading and normalization
- `topic_explorer/embeddings.py`: embedding providers
- `topic_explorer/clustering.py`: clustering and topic summarization
- `topic_explorer/analysis.py`: semantic ranking helpers
- `samples/news_sample.jsonl`: sample news dataset
- `tests/`: unit tests for the main pipeline pieces

## Default Workflow

1. Inspect the existing code before making changes.
2. Prefer the repo’s existing patterns over introducing new abstractions.
3. Keep changes tightly scoped to the requested feature.
4. Add or update tests for behavior that changes.
5. Verify the change with the smallest useful test or demo run.

## Branching And Commits

- Always create a new branch for the feature or fix being worked on.
- Keep commits short and focused.
- Use clear commit messages that describe the change in plain language.
- Avoid giant catch-all commits unless the task truly requires one.

## Pull Requests

- Open a GitHub pull request when the work is ready.
- Keep the PR description concise and include:
  - what changed
  - how it was tested
  - any constraints or follow-up work
- Link related issues or notes when available.

## Useful Commands

- `python -m unittest discover -s tests -v`
- `python -m compileall topic_explorer`
- `python -m topic_explorer.cli demo --input samples/news_sample.jsonl`
- `python -m topic_explorer.cli serve`

## Notes For Agents

- The repository currently includes a fallback embedding provider, so the pipeline can run without an OpenAI key.
- The sample dataset is intentionally small and is meant for smoke testing, not production evaluation.
- Do not overwrite user changes in unrelated files.

