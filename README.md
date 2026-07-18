# rag — SEC filings analyst

Production-shaped RAG over SEC EDGAR filings: hexagonal core, hybrid retrieval with
server-side RRF, contextual chunk enrichment, small-to-big expansion, dedicated
reranking, query routing, and a two-layer evaluation harness. Every strategy —
chunking, embedding, reranking, storage — is injected behind a port, so the SEC
corpus is just one adapter among many.

## Stack

| Concern | Choice |
|---|---|
| Vector store | Qdrant v1.18 (Docker), dense + sparse, server-side RRF fusion |
| Embeddings | `qwen/qwen3-embedding-8b` via OpenRouter (`$0.01`/M tokens) |
| Answers | `google/gemini-3-flash-preview` via OpenRouter |
| Enrichment/routing | `deepseek/deepseek-v4-flash` (auto prompt caching) |
| Reranking | `nvidia/llama-nemotron-rerank-vl-1b-v2:free` via OpenRouter `/rerank` (free; or LLM listwise, config switch) |
| API | FastAPI, fully async |
| Parents store | SQLite |

One API key (OpenRouter) covers embeddings, generation, and reranking.

## Quickstart

```sh
cp .env.example .env         # fill in RAG_OPENROUTER__API_KEY and EDGAR_USER_AGENT
uv sync --group dev
docker compose up -d qdrant

# 1. download filings -> data/edgar/*.jsonl
uv run python scripts/download_edgar.py --tickers NVDA,AMD,MSFT --since 2023

# 2. index them (chunk -> contextualize -> embed -> upsert)
uv run python scripts/ingest.py --data data/edgar

# 3. serve and ask
uv run uvicorn rag.main:app --port 8000
curl -X POST localhost:8000/query -H "content-type: application/json" \
  -d '{"question": "How did NVDA describe data center demand in its latest 10-K?"}'
```

Or run everything containerized: `docker compose up --build`.

## API

- `POST /query` — routed, hybrid-retrieved, reranked, cited answer
- `POST /search` — retrieval only (debugging, evals)
- `POST /ingest` — index a JSONL directory (small runs; use `scripts/ingest.py` for big ones)
- `GET /health` — liveness + indexed chunk count

## Evaluation

```sh
uv run python scripts/make_golden.py --data data/edgar --count 50   # draft, then curate by hand
uv run python scripts/evaluate.py --golden eval/golden.jsonl --k 8  # deterministic IR metrics
uv run python scripts/evaluate.py --golden eval/golden.jsonl --judge # + LLM-judged answers
```

## Development

```sh
uv run pytest -q          # 93 tests, no network, no docker needed
uv run mypy               # strict
uv run ruff check src tests scripts
```

Docs: [architecture](docs/architecture.md) · [scaling to 1M documents](docs/scaling-to-1m.md)
Learning path: `git switch learn/rebuild` and follow `LEARNING_PATH.md`.
