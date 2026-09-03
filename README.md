# measured-rag

A retrieval system where every component was benchmarked and most were deleted.

The interesting result is not that it works. It is **which parts turned out not to
matter.** Reranking cost 280× the latency for 2% more accuracy. Hybrid search made
results worse. What mattered instead was a change most write-ups treat as a
footnote: making each chunk say what it is, and sizing chunks to the embedding
model rather than to a round number.

Every claim below is measured, reproducible from this repository, and stated with
the configuration that produced it.

---

## The headline

On [BEIR SciFact](https://github.com/beir-cellar/beir) — a public benchmark with
300 human-judged queries that published retrieval systems report scores on:

| system | nDCG@10 | latency |
|---|---|---|
| **this system: hybrid + bge-reranker** | **0.732** | 15.8 s/query |
| this system: dense + bge-reranker | 0.725 | 32.8 s/query |
| **this system: dense only** | **0.716** | **0.06 s/query** |
| bge-small-en-v1.5, whole document *(published)* | 0.713 | — |
| SPLADEv2 *(published)* | 0.693 | — |
| ColBERT *(published)* | 0.671 | — |
| BM25, Anserini *(published)* | 0.665 | — |
| ANCE *(published)* | 0.507 | — |
| this system: sparse only | 0.456 | 0.8 s/query |
| DPR *(published)* | 0.318 | — |

*Published figures from the BEIR paper and the MTEB leaderboard.*

Read the third row, not the first. **Plain dense retrieval scores 0.716 in 56
milliseconds** — above the published figure for the same embedding model, and 280×
faster than the configuration that beats it by 0.016.

And the history of that number is the point of the whole project: before short
documents stopped being split, the identical system scored **0.550**. Sizing chunks
to the embedder was worth **0.166**. Everything layered on top was worth **0.016**.

---

## What actually mattered: chunks that say what they are

Lift a sentence out of a document and it loses its identity. *"Revenue increased
12% compared to the prior period"* names no company and no year, so it is
indistinguishable from the same sentence in a competitor's report. Embed it, and
the vector encodes "revenue went up a bit" — because nothing else is in the text.

The fix is to write that identity into the text **before** embedding:

```
company: NVDA | form_type: 10-K | fiscal_year: 2026 | section: Item 7

Revenue increased 12% compared to the prior period.
```

The reader still sees only the sentence. The embedding model sees both.

Measured on two indexes over identical data — same chunks, same model, same
questions — differing only in whether chunks describe themselves (nDCG@5):

| approach | plain chunks | self-describing |
|---|---|---|
| dense only | 0.307 | **0.734** |
| sparse only | 0.218 | 0.263 |
| hybrid (dense + sparse fused) | 0.294 | 0.600 |
| hybrid + small-to-big + rerank | 0.337 | 0.663 |
| **dense + small-to-big + filter** | 0.722 | **0.805** |
| dense + small-to-big + rerank + filter | 0.731 | 0.811 |

Plain dense search **more than doubled** without a single change to the search
itself. And the elaborate pipeline on plain chunks (0.677) loses to the simplest
possible search on self-describing ones (0.734), at a fraction of the latency. The
machinery existed to compensate for chunks that could not identify themselves.

Where documents already carry metadata this costs **nothing** — no model call, no
hallucination risk, fully reproducible. Where they do not, a model writes the
description instead, chosen per document rather than per corpus.

---

## Two things everyone recommends that measured worse

**Hybrid search.** Dense alone: 0.734. Add sparse and fuse: **0.600**. Reciprocal
rank fusion weighs both input lists equally, so blending a strong ranking with a
weak one lands in between. Our sparse leg scores 0.263 alone, because every
document in that corpus uses near-identical vocabulary.

**Reranking.** 0.805 without, 0.811 with — six thousandths of a point, for 40 ms
→ 1.2 s. On the public benchmark, 2% accuracy for 280× the latency.

Neither is a bad technique. Both are answers to failures this corpus did not have
once chunks could identify themselves. That is the argument: **measure before you
adopt.**

---

## Proving it generalises

A system tuned on one corpus that only reports numbers from that corpus has proven
nothing. This was run against two deliberately opposite datasets:

| | SEC filings | BEIR SciFact |
|---|---|---|
| documents | 38 annual reports, 100–400 pages | 5,183 scientific abstracts |
| length | ~50,000 chars per section | ~1,300 chars |
| metadata | rich (company, year, section) | title only |
| labels | verified against source text | official human judgements |
| role | where the design was developed | where it was tested |

The second corpus is what caught the biggest bug. Chunk sizes tuned for 50,000-char
filing sections were shredding 1,300-char abstracts into thirds — invisible on the
first corpus, worth 0.166 nDCG on the second.

---

## Architecture

Ports and adapters. Nine interfaces; the core depends only on them.

```
      api/  ──────┐                    ┌────── adapters/
   (FastAPI edge) │                    │  (vendors & formats)
                  ▼                    ▼
             application/  ──uses──▶  ports/  ◀──implements──
              (use cases)          (9 interfaces)
                  │
                  ▼
              domain/   ← frozen dataclasses, stdlib only
```

This is often over-engineering. Here it paid for itself four times: swapping hosted
embeddings for on-device ONNX when a quota ran out, switching the vector store from
a server to an embedded library when Docker failed, running four rerankers against
one index, and comparing three expansion strategies. **No use case changed for any
of them.**

| port | implementations |
|---|---|
| `ChunkEnricher` | metadata · llm · adaptive |
| `ChunkingStrategy` | recursive · parent-child |
| `EmbeddingProvider` | local ONNX · OpenRouter |
| `VectorStore` | Qdrant (server or embedded), dense/sparse/hybrid |
| `ContextExpander` | parents · neighbour window · none |
| `Reranker` | local cross-encoder · OpenRouter · LLM listwise · passthrough |
| `DocumentSource` | JSONL · BEIR · SEC EDGAR |
| `DocumentStore` | SQLite (by id, and by position) |
| `ChatModel` | OpenRouter |

Retrieval and indexing run entirely on-device and need no API key. Only answer
generation calls out.

---

## Measuring it

Three harnesses, because each answers a different question.

**A verified golden set.** Question/document pairs checked against the source text
before being written — a label that does not hold fails loudly rather than
producing confident nonsense.

**Self-supervised probes.** Lift a sentence from a random chunk, search with it;
the chunk it came from is a correct answer by construction. Turns any corpus into
thousands of questions with no labelling. Two corrections were needed to stop it
measuring its own noise: probes drawn from boilerplate repeated verbatim across
documents cannot identify their source, and table-of-contents debris is a page
number pretending to be a question. Fixing both moved the score from 79.0% to
85.0% without touching the system.

**A public benchmark.** So the number means something to someone who has never
seen this data.

```sh
uv run pytest -q -m "not slow"        # 174 tests, no network, no models, no docker

# index any JSONL corpus, entirely locally
RAG_QDRANT__PATH=data/qdrant_local uv run python scripts/ingest.py --data data/mycorpus

# compare every architecture against a golden set
uv run python scripts/benchmark_retrieval.py --golden eval/golden.jsonl --k 5

# generate thousands of probe questions from the corpus itself
uv run python scripts/probe_benchmark.py --probes 300 --k 5

# the public benchmark
uv run python scripts/beir_ingest.py --dataset data/beir/scifact
uv run python scripts/beir_benchmark.py --dataset data/beir/scifact --k 10
```

---

## What is not proven

Every number here is **retrieval**. Whether generated answers are faithful to
their sources, whether citations resolve to passages that support them, and
whether the system refuses when the corpus has no answer are all **untested**. The
judge is written and unit-tested; it has never been run against real data.

The sparse implementation is weak — 0.456 against published BM25's 0.665. It is
term frequency over hashed tokens with the database supplying IDF, not a tuned
BM25 with length normalisation. "Hybrid did not help" should therefore be read as
"hybrid did not help *with this sparse implementation*".

Scale claims beyond 33,000 chunks are arithmetic, not measurement.

---

## Reading further

- **[docs/GUIDE.md](docs/GUIDE.md)** — a walkthrough assuming no prior knowledge:
  what retrieval-augmented generation is, what an embedding actually is, why each
  technique exists and which failure it answers, then the code in build order and
  how to read every number above.
- [docs/architecture.md](docs/architecture.md) — request flow and design decisions
- [docs/scaling-to-1m.md](docs/scaling-to-1m.md) — cost and memory arithmetic

Branches: `main` is this benchmark work. `meridian` applies it to a single client
scenario with acceptance criteria. `learn/rebuild` strips the implementations and
keeps the tests, as a guided rebuild.
