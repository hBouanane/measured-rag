# Scaling to a million documents

Everything measured in this project ran on corpora of five to thirty three
thousand chunks. This document is the arithmetic for a much larger one, and it is
labelled arithmetic rather than measurement, because that is what it is.

The SEC corpus is used as the worked example since it is the larger of the two,
but the reasoning applies to any collection.

## The shape of the problem

One million filing sections is roughly sixty to eighty thousand annual and
quarterly filings — near enough every one filed by every US public company over
about three years. Chunked at the defaults, that is:

- about **1M parent chunks**, stored as text in SQLite, which is cheap
- about **6M child chunks**, the things that actually get embedded

## Embedding cost, and why it is nearly zero here

The default embedding model runs **on your own hardware**, so the marginal cost of
embedding six million chunks is electricity and wall-clock time rather than an
invoice. On a normal CPU the local model processes on the order of a few hundred
chunks per second, which puts a six-million-chunk index in the region of several
hours, and it parallelises across machines because ingestion is idempotent per
document.

If you switch to a hosted embedding provider, the arithmetic changes: six million
chunks at roughly 250 tokens each is about 1.5 billion tokens, which at a typical
$0.01 per million is around **$15**. Cheap in absolute terms, but it also means
every query embedding leaves your network, which the on-device default avoids.

## Enrichment cost, which depends entirely on which strategy you use

This is where the two enrichment strategies diverge sharply, and it is the main
reason the metadata strategy exists.

**Metadata enrichment costs nothing.** It renders fields the corpus already
carries into the text. Six million chunks, zero model calls, no rate limits.

**Model-written enrichment costs one call per chunk.** Six million calls. Even at
aggressive prompt-caching rates this lands somewhere in the **hundreds of
dollars**, and at free-tier rate limits it would take years. Reserve it for the
documents that genuinely have no usable metadata — which is exactly what the
adaptive strategy does, per document.

## Memory

Qdrant's own sizing rule is `vectors × dimensions × 4 bytes × 1.5`, where the
extra half accounts for the index structure on top of the raw vectors.

At the default 384 dimensions: `6M × 384 × 4 × 1.5` ≈ **13 GB**. That fits on a
single ordinary machine, which is worth noticing, because a great deal of RAG
writing assumes you need a cluster.

Larger embedding models are the thing that changes this. A 4096-dimension model
would need roughly 147 GB for the same corpus, which is a different class of
infrastructure entirely. If you are choosing an embedding model, you are also
choosing a memory budget, and the two decisions should be made together.

If you do need to reduce it:

1. **Quantisation.** Scalar int8 stores each dimension in one byte instead of
   four, cutting memory roughly fourfold, with the original vectors kept on disk
   for rescoring the top candidates. Qdrant supports this directly.
2. **Fewer dimensions.** Some models are trained so their vectors can be
   truncated with modest loss. Verify the loss on your own benchmark rather than
   trusting the claim.
3. **On-disk storage** for vectors and payloads, trading latency for memory.

## What breaks first as you grow

| Symptom | Where to look |
|---|---|
| Ingestion takes too long | raise `document_concurrency`, shard the corpus across workers; ingestion is idempotent per document so parallel runs are safe |
| Precision falls as the corpus grows | this is the regime where reranking finally earns its cost — re-run `benchmark_retrieval.py` and check, rather than assuming either way |
| A filter matches nothing | already handled: retrieval retries unfiltered rather than returning an empty result |
| Questions about the whole corpus | "what themes recur across every filing" cannot be answered by top-k retrieval at any scale, because no single chunk contains the answer; that needs a summary index, which plugs in behind the existing ports |
| Multiple versions of the same document | metadata already carries filing date and fiscal year; recency weighting belongs in `RetrievalService` |

## The honest closing note

The measurements in this repository say that on a corpus of tens of thousands of
chunks, self-describing chunks and correctly sized chunks dominate, while hybrid
search and reranking did not earn their cost.

Both of those conclusions are **scale-dependent**, and it would be wrong to carry
them upward without checking. Reranking exists because first-stage precision
degrades as a collection grows and the top results fill with near-duplicates; at
a million documents that pressure is real in a way it is not at thirty thousand.
The correct response is not to assume the finding holds, and not to assume it
flips, but to re-run the same benchmark on the larger corpus — which is why the
harness is part of this repository rather than a one-off script that produced the
numbers and was thrown away.
