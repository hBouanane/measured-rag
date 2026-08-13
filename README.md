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

The generation models default to OpenRouter's free tier, which is rate-limited
(20 req/min, and a shared daily cap). Swap to paid models via `.env` before real
query volume — see [scaling to 1M documents](docs/scaling-to-1m.md). Ingestion and
retrieval need no API key at all.

## Quickstart

```sh
cp .env.example .env         # fill in RAG_OPENROUTER__API_KEY and EDGAR_USER_AGENT
uv sync --group dev
docker compose up -d qdrant

# 1. download filings -> data/edgar/*.jsonl
uv run python scripts/download_edgar.py --tickers NVDA,AMD,MSFT --since 2023 --out data/edgar

# 2. index them (chunk -> enrich -> embed -> upsert)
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

### Against published systems (BEIR SciFact, 300 judged queries)

BEIR is the suite retrieval papers report on, so these numbers sit next to other
people's rather than only next to our own. Run it with:

```sh
uv run python scripts/beir_ingest.py --dataset data/beir/scifact
uv run python scripts/beir_benchmark.py --dataset data/beir/scifact --k 10
```

| system | nDCG@10 | latency |
|---|---|---|
| **ours: hybrid + bge-reranker** | **0.732** | 15.8 s/q |
| ours: dense + bge-reranker | 0.725 | 32.8 s/q |
| **ours: dense** | **0.716** | **0.06 s/q** |
| bge-small-en-v1.5 (whole doc) *published* | 0.713 | — |
| ours: dense + MiniLM-L12 | 0.713 | 4.9 s/q |
| ours: hybrid | 0.695 | 0.7 s/q |
| SPLADEv2 *published* | 0.693 | — |
| ColBERT *published* | 0.671 | — |
| BM25 (Anserini) *published* | 0.665 | — |
| ANCE *published* | 0.507 | — |
| ours: sparse | 0.456 | 0.8 s/q |
| DPR *published* | 0.318 | — |

*Published figures: BEIR paper and MTEB leaderboard.*

The row that matters is not the top one. **Plain dense retrieval scores 0.716 at
56 ms — above the published number for the same embedding model, and 280× faster
than the reranked variant that beats it by 0.016.** Reranking wins the leaderboard
and loses the engineering argument.

Two honest caveats. Our sparse leg (0.456) is far below published BM25 (0.665)
because the encoder is term frequency over hashed tokens with server-side IDF, not
a tuned BM25 — yet it still lifts the reranked variant, because a weak second
opinion still adds candidates the reranker can promote. And this corpus reached
0.716 only after short documents stopped being split: at 500-character chunks the
same pipeline scored **0.550**.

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

Filtering still adds 0.07 on top of enrichment (0.734 → 0.805), but it depends on the
router extracting a correct filter, and a router that invents one silently empties the
result set. Enrichment needs nothing at query time, which is why it carries the load
and filtering is the bonus.

## Development

```sh
uv run pytest -q -m "not slow"   # 134 tests, no network, no models
uv run pytest -q                 # + tests that load real ONNX models
uv run mypy                      # strict
uv run ruff check src tests scripts
```

Docs: [architecture](docs/architecture.md) · [scaling to 1M documents](docs/scaling-to-1m.md)
Learning path: `git switch learn/rebuild` and follow `LEARNING_PATH.md`.
