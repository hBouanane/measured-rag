# Architecture

## The hexagon

Dependencies point inward only. The core never imports a vendor.

```
        api (FastAPI)                    adapters
             │                              │
             ▼                              ▼
  application ──────depends on────────▶  ports  ◀──implemented by── adapters
       │                                                        openrouter/  qdrant/
       ▼                                                        chunking/    storage/
    domain (pure dataclasses, no imports)                       edgar/       sources/
```

- **domain** — `Document`, `Chunk`, `ScoredChunk`, `RoutedQuery`, `Answer`. Frozen
  dataclasses, stdlib only.
- **ports** — ABCs the application depends on: `ChunkingStrategy`, `EmbeddingProvider`,
  `VectorStore`, `Reranker`, `ChatModel`, `DocumentSource`, `DocumentStore`.
- **application** — the use cases, written entirely against ports. Testable with
  in-memory fakes (`tests/fakes.py`); zero network in the unit suite.
- **adapters** — one folder per vendor/format. Swapping Qdrant for another store or
  OpenRouter for another provider touches only an adapter and `container.py`.
- **container.py** — the composition root: the single place that decides which
  adapter backs which port, driven by `config.py`.

## Query flow — and which failure each stage fixes

```
question
   │
   ▼
QueryRouter ──── vague/multi-part queries fail single-shot retrieval →
   │             classify intent (lookup/synthesis/comparison), decompose into
   │             sub-queries, infer metadata filters
   ▼
per sub-query: embed + hybrid search ──── pure dense misses exact terms
   │             (tickers, "Item 1A", figures); pure keyword misses paraphrase →
   │             Qdrant fuses dense + sparse server-side with RRF
   ▼
RRF fusion across sub-queries ──── score scales differ across searches →
   │             rank-based fusion needs no calibration
   ▼
parent expansion ──── small chunks match precisely but starve the generator →
   │             swap child for its parent section (small-to-big)
   ▼
Reranker ──── recall-stage top-k is noisy at scale; precision collapses →
   │             cross-encoder rescoring of ~24 candidates
   ▼
AnswerService ──── hallucination → numbered sources, mandatory [n] citations,
                 refuse when sources don't contain the answer
```

## Ingestion flow

```
DocumentSource → ChunkingStrategy → ChunkContextualizer → EmbeddingProvider → VectorStore
 (EDGAR jsonl)    (parent-child)     (situating blurb        (batched)         (dense+sparse)
                                      prepended before                └─ parents → DocumentStore
                                      embedding — contextual                       (SQLite)
                                      retrieval)
```

Idempotent per document: re-ingesting deletes the document's chunks first.
Failures are recorded per document, never fatal to the run.

## Design decisions worth knowing

- **Async ports** for all I/O; chunking stays sync (pure CPU). Ingestion overlaps
  LLM calls with a semaphore; the API serves concurrent requests naturally.
- **Sparse encoding is client-side TF, server-side IDF** (`modifier=idf`): ~40
  transparent lines instead of an onnx dependency, and BM25-equivalent scoring.
- **Contextual retrieval is optional per config** — it multiplies ingestion LLM
  calls by chunk count. Dev default is `tencent/hy3:free`, reasoning enabled;
  at bulk-ingestion scale swap to `deepseek/deepseek-v4-flash`, whose automatic
  prompt caching makes the repeated-document pattern cheap (~$0.02/M cached
  input) — see [scaling to 1M](scaling-to-1m.md).
- **Embeddings default to on-device ONNX** (`RAG_EMBEDDING__PROVIDER=local|openrouter`).
  Embedding is the highest-volume call in the system — one per chunk at ingest,
  one per sub-query at search — so running it locally removes the dominant cost
  and rate-limit pressure, and keeps ingestion working offline. The vector store
  takes its dimension from whichever embedder the container built, so the two
  can never drift apart; switching providers means re-indexing.
- **Reranker strategy switch** (`RAG_RETRIEVAL__RERANKER=rerank_api|llm`): the
  dedicated rerank endpoint (default `nvidia/llama-nemotron-rerank-vl-1b-v2:free`)
  is faster and free; the LLM listwise adapter shows the pattern and works with
  zero extra models.
- **Graceful degradation**: router failure → plain lookup; rerank failure →
  first-stage order; one bad document → recorded, run continues.
