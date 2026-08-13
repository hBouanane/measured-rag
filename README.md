# rag — SEC filings analyst

RAG over SEC EDGAR filings, built around one idea: **a chunk should say what it is.**
Lifted out of its filing, "revenue grew 12%" names no company and no period, so it
is indistinguishable from the same sentence in a competitor's 10-K. Writing that
identity into the text before embedding is worth more than every retrieval
refinement layered on top of it — measured below.

Every strategy — enrichment, chunking, embedding, search mode, reranking, storage —
is injected behind a port, which is what made the measurement possible.

## Stack

| Concern | Choice |
|---|---|
| Enrichment | adaptive: document metadata where the source declares itself, an LLM where it doesn't |
| Vector store | Qdrant v1.18 (Docker), dense + sparse, server-side RRF |
| Embeddings | `BAAI/bge-small-en-v1.5` on-device via ONNX (384-dim, no quota) — or OpenRouter |
| Answers / routing | `nvidia/nemotron-3-super-120b-a12b:free` and `nemotron-3.5-lightning:free` via OpenRouter |
| Reranking | off by default (see numbers); local cross-encoder, OpenRouter rerank, or LLM listwise |
| API | FastAPI, fully async |
| Parents store | SQLite |

Retrieval and ingestion run entirely on-device; OpenRouter is used only for
generation, at ~2 calls per question.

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

- `POST /query` — routed, retrieved, reranked (optional), cited answer
- `POST /search` — retrieval only (debugging, evals)
- `POST /ingest` — index a JSONL directory (small runs; use `scripts/ingest.py` for big ones)
- `GET /health` — liveness + indexed chunk count

## Evaluation

```sh
# golden set built from the corpus itself — every question/section pairing is
# verified against the text, so a wrong label fails loudly instead of skewing metrics
uv run python scripts/make_edgar_golden.py --data data/ab --out eval/golden.jsonl

# compare retrieval strategies (offline, no API quota)
uv run python scripts/benchmark_retrieval.py --golden eval/golden.jsonl --k 5

# end-to-end metrics incl. LLM-judged answers (needs OpenRouter quota)
uv run python scripts/evaluate.py --golden eval/golden.jsonl --k 8 --judge
```

### Does enrichment earn its place?

Two indexes, same 13,311 chunks from 5 companies, same embedder, same 71 questions —
differing only in whether chunks describe themselves (`top_k=5`):

| approach | raw chunks | **enriched** |
|---|---|---|
| dense only | 0.307 | **0.734** |
| lexical only (BM25) | 0.218 | 0.263 |
| hybrid + RRF | 0.294 | 0.600 |
| hybrid + s2b + rerank | 0.337 | 0.663 |
| hybrid + s2b + rerank + filter | 0.677 | 0.781 |
| dense + filter | 0.714 | 0.797 |
| **dense + s2b + filter** | 0.722 | **0.805** |
| dense + s2b + rerank + filter | 0.731 | **0.811** |

*(nDCG@5. Every question names a company; all five file near-identical sections.)*

**Naive dense search over enriched chunks (0.734) beats the full pipeline over raw
chunks (0.677) at 38× the speed.** The elaborate machinery existed to compensate for
chunks that could not identify themselves; once they can, most of it is overhead:

- **The lexical leg is negative.** Alone it scores 0.263; fused it costs 0.030
  (0.811 → 0.781). Every filer writes the same words, so keyword matching cannot
  discriminate. `search_mode` therefore defaults to `dense`.
- **Reranking buys +0.006 for +1.2s/query.** Off by default. Turn it on where
  first-stage precision is genuinely poor.
- **Small-to-big helps only once parents are enriched too** — before that fix it
  was invisible, and reranking against un-enriched text *cost* 0.17 nDCG.

Best value: **`dense + small-to-big + filter` — 0.805 nDCG@5 at 40ms/query**, 99% of
peak quality for 3% of the latency.

These defaults are measured on this corpus, not universal. A corpus with distinctive
vocabulary may well prefer hybrid — that is what the benchmark is for.

The lesson generalizes: on a corpus of near-duplicates, structured filtering beats
better ranking. That is why the query router extracts filters, and why
[contextual retrieval](docs/architecture.md) prepends entity/period to each chunk
before embedding — it puts the discriminator into the embedded text.

## Development

```sh
uv run pytest -q          # 93 tests, no network, no docker needed
uv run mypy               # strict
uv run ruff check src tests scripts
```

Docs: [architecture](docs/architecture.md) · [scaling to 1M documents](docs/scaling-to-1m.md)
Learning path: `git switch learn/rebuild` and follow `LEARNING_PATH.md`.
