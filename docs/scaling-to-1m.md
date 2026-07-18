# Scaling to 1M documents

The architecture is scale-ready; this is the math and the order of operations for
taking it there. Prices and formulas verified against live APIs/docs, July 2026.

## The shape of 1M SEC documents

1M filing sections ≈ 60–80k filings ≈ every 10-K/10-Q from all ~8k US filers for
~3 years. Chunked parent-child (3000/500 chars) that is roughly:

- ~1M parents (~250k tokens each of SQLite payload — cheap)
- **~6M child chunks ≈ 1.5B embedded tokens** (with context blurbs)

## Cost at that scale

| Item | Rate | Cost |
|---|---|---|
| Embedding 1.5B tokens | qwen3-embedding-8b $0.01/M | **~$15** |
| Context blurbs, 6M chunks × ~2k cached doc tokens | deepseek-v4-flash, $0.02/M cached reads | **~$250–400** |
| Re-embedding migration (model swap) | same as initial | ~$15 again — cheap; the *re-indexing time* is the real cost |
| Queries | rerank $0 (free tier) + answer ~$0.003 | ~$0.003/query |

`:free` OpenRouter models are rate-limited (20 req/min, 50-1000 req/day depending
on account credit) — fine for dev, but swap `RAG_OPENROUTER__RERANK_MODEL` to a
paid reranker (e.g. `cohere/rerank-4-fast`, $0.002/query) before running query
volume that would hit those caps.

Contextual retrieval dominates ingestion cost. Levers: contextualize only
high-value sections (1A, 7), or use the free-tier nemotron models for blurbs.

## RAM at that scale (Qdrant formula: `n × dim × 4B × 1.5`)

6M × 4096d fp32 = **~147 GB** — does not fit a laptop. In order of preference:

1. **Truncate embeddings client-side** to 1024–2048 dims (Matryoshka; qwen3
   supports it, OpenRouter has no `dimensions` param so slice + renormalize
   yourself): 4096→1024 cuts to ~37 GB for ~1–2% recall loss.
2. **Scalar int8 quantization** (÷4) with original vectors `on_disk` + rescoring:
   ~9 GB resident.
3. **TurboQuant TQ4** (Qdrant 1.18): scalar-quant recall at 2× its compression.
4. HNSW `m`/`ef` tuning and `max_resident_memory_percent` strict-mode guardrails.

Combined (1024d + int8): **~10 GB RAM** for 6M vectors — one box again.

## What breaks first, and the fix

| Symptom | Fix in this codebase |
|---|---|
| Precision rot in top-k | Already two-stage; raise `first_stage_k`, keep rerank at 24 |
| Ingestion wall-clock | `document_concurrency` up; shard the JSONL dirs across workers — the pipeline is idempotent per document, so parallel runs are safe |
| Filter selectivity kills recall | payload indexes already created; move hot tenants to `is_tenant: true` |
| Global questions ("themes across all filers") | top-k fundamentally can't; add a summary-tree adapter behind `VectorStore` or a LazyGraphRAG-style pass — the port boundary is where it plugs in |
| Conflicting versions of a filing | metadata already carries `filing_date`/`fiscal_year`; add recency weighting in `RetrievalService` |

## The honest tradeoff sentence

Hybrid + contextual + rerank costs ~$400 to index 1M docs and ~5ms extra RAM
planning, and buys the ~49–67% retrieval-failure reduction that Anthropic
measured for contextual retrieval combined with hybrid search and reranking —
against which flat dense-only retrieval at this scale loses silently.
