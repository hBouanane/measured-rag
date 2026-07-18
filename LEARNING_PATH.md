# Rebuild the system yourself

This branch keeps the **domain models, ports, and the full test suite** from `main`,
but the interesting implementations are stubbed with `NotImplementedError`. The
tests are your spec: a milestone is done when its test file goes green. Never edit
a test.

```sh
uv sync --group dev
uv run pytest -q            # your scoreboard — watch failures shrink
uv run pytest tests/test_fusion.py -q   # work one milestone at a time
```

Rules of the game:
- Red first is already done for you — every stub fails. Make it green, then refactor.
- `uv run mypy` must stay clean; the types are part of the design.
- When stuck, `git diff main -- <file>` shows the reference implementation. Use it
  like a solution manual: only after a real attempt.

---

## M1 — Reciprocal Rank Fusion · `src/rag/application/fusion.py`
`uv run pytest tests/test_fusion.py`
Merging result lists whose scores live on different scales (dense cosine vs BM25 vs
different sub-queries). Rank-based fusion sidesteps calibration entirely.
**Think:** why would averaging raw scores across lists be wrong? What does the
constant k=60 dampen?

## M2 — Chunking strategies · `src/rag/adapters/chunking/`
`uv run pytest tests/test_chunkers.py`
The Strategy pattern earning its keep: `split_text` (greedy packing at the coarsest
separator that fits), then `RecursiveChunker` and `ParentChildChunker` composed on
top. **Think:** why embed small children but hand the LLM their parents? Why must
chunk ids be deterministic?

## M3 — Sparse encoding · `src/rag/adapters/qdrant/sparse.py`
`uv run pytest tests/test_sparse_encoder.py`
BM25's client half: term frequencies with stable hashed indices. Qdrant applies IDF
server-side (`modifier=idf`). **Think:** why can't you use Python's built-in
`hash()` here? Where does the IDF half live and why can't the client compute it?

## M4 — Contextual retrieval · `src/rag/application/contextualizer.py`
`uv run pytest tests/test_contextualizer.py`
Anthropic's trick: prepend an LLM-written situating blurb before embedding, so
"revenue declined 12%" stops being ambiguous. **Think:** why prepend at *index*
time instead of rewriting at *query* time? Why must a failed blurb never fail the
ingestion run?

## M5 — Ingestion pipeline · `src/rag/application/ingestion.py`
`uv run pytest tests/test_ingestion.py`
chunk → contextualize → embed → index, idempotent per document, failures recorded
not raised. **Think:** how do you tell parents from leaves given only `parent_id`
links? Why delete before upsert?

## M6 — Query routing · `src/rag/application/routing.py`
`uv run pytest tests/test_routing.py`
A cheap LLM classifies intent, decomposes into sub-queries, infers filters —
retrieval adapts instead of treating every query the same. **Think:** why drop
filter fields the model invents? What is the correct behavior when the router
itself fails?

## M7 — Two-stage retrieval · `src/rag/application/retrieval.py`
`uv run pytest tests/test_retrieval.py`
The heart: per-sub-query hybrid search → RRF → parent expansion → rerank.
**Think:** why rerank against the *original* question, not the rewritten
sub-query? Why does the parent keep its best child's score?

## M8 — Cited answering · `src/rag/application/answering.py`
`uv run pytest tests/test_answering.py`
Numbered sources, mandatory `[n]` citations, refuse when sources are empty.
**Think:** why parse citations *after* generation instead of trusting the model?
Why do explicit user filters override routed ones?

## M9 — LLM listwise reranker · `src/rag/adapters/reranking/llm_reranker.py`
`uv run pytest tests/test_llm_reranker.py`
RankGPT-style: one prompt, a permutation out, and the paranoia to sanitize it
(dupes, out-of-range, missing indices). **Think:** what are the three ways a
model-produced permutation can be malformed?

## M10 — Retrieval metrics · `src/rag/evaluation/metrics.py`
`uv run pytest tests/test_eval_metrics.py`
recall@k, MRR, nDCG from scratch — the quantified-tradeoff muscle. **Think:** which
of the three notices *where* in the list the hit landed? Why dedupe document ids
before scoring?

## M11 — EDGAR section splitting · `src/rag/adapters/edgar/sections.py`
`uv run pytest tests/test_edgar_sections.py`
Real-world parsing: every item appears twice (table of contents + body). The body
occurrence is the one with the most content before the next heading. **Think:**
why is "longest span wins" more robust than "skip the first occurrence"?

---

## Finish line

```sh
uv run pytest -q && uv run mypy        # everything green, strictly typed
docker compose up -d qdrant
uv run python scripts/download_edgar.py --tickers NVDA --since 2024
uv run python scripts/ingest.py --data data/edgar
uv run uvicorn rag.main:app --port 8000   # then POST /query and read your citations
```

Then explain out loud, without notes: the query flow stage by stage, and which
retrieval failure each stage exists to fix. That explanation *is* the skill.
