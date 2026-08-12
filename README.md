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
| Embeddings | `BAAI/bge-small-en-v1.5` on-device via ONNX (384-dim, no quota) — or OpenRouter, config switch |
| Answers | `tencent/hy3:free` via OpenRouter, reasoning enabled |
| Enrichment/routing | `tencent/hy3:free` (same model, reasoning enabled) |
| Reranking | `nvidia/llama-nemotron-rerank-vl-1b-v2:free` via OpenRouter `/rerank` (free; or LLM listwise, config switch) |
| API | FastAPI, fully async |
| Parents store | SQLite |

All defaults are free-tier OpenRouter models — zero cost to run this end to end,
but rate-limited (20 req/min, 50–1000 req/day). Swap to paid models
(`qwen/qwen3-embedding-8b`, `deepseek/deepseek-v4-flash`, ...) via `.env` before
bulk ingestion or production query volume — see
[scaling to 1M documents](docs/scaling-to-1m.md).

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
# golden set built from the corpus itself — every question/section pairing is
# verified against the text, so a wrong label fails loudly instead of skewing metrics
uv run python scripts/make_edgar_golden.py --data data/edgar --out eval/golden.jsonl

# compare retrieval strategies (offline, no API quota)
uv run python scripts/benchmark_retrieval.py --golden eval/golden.jsonl --k 5

# end-to-end metrics incl. LLM-judged answers (needs OpenRouter quota)
uv run python scripts/evaluate.py --golden eval/golden.jsonl --k 8 --judge
```

Measured on this corpus (2767 chunks, 63 sections, 20 questions):

| strategy | recall@10 | MRR | nDCG@10 | sec/query |
|---|---|---|---|---|
| no rerank | 0.942 | 0.836 | 0.831 | 0.04 |
| local cross-encoder | 0.958 | 0.820 | 0.862 | 1.38 |

Reranking buys +0.031 nDCG for +1.3s/query here — a poor trade, because hybrid
search alone already reaches 0.94 recall on a 63-section corpus. Reranking earns
its cost when first-stage precision collapses; see [scaling to 1M](docs/scaling-to-1m.md).

## Development

```sh
uv run pytest -q          # 93 tests, no network, no docker needed
uv run mypy               # strict
uv run ruff check src tests scripts
```

Docs: [architecture](docs/architecture.md) · [scaling to 1M documents](docs/scaling-to-1m.md)
Learning path: `git switch learn/rebuild` and follow `LEARNING_PATH.md`.
