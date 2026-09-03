# measured-rag

A benchmark harness for retrieval architectures. Every component is swappable
behind an interface, so configurations can be compared against each other on the
same data instead of chosen by reputation.

Built because most RAG write-ups recommend techniques without measuring them.

## What can be compared

| dimension | options |
|---|---|
| enrichment | metadata · llm · adaptive · none |
| chunking | parent-child · recursive · whole-below-threshold |
| search | dense · sparse · hybrid (server-side RRF) |
| expansion | parents · neighbour window · none |
| reranking | local cross-encoder · rerank API · LLM listwise · none |
| embeddings | on-device ONNX · hosted API |

Retrieval and indexing run on-device and need no API key. Only answer generation
calls out.

## Running it

```sh
uv sync --group dev
uv run pytest -q -m "not slow"          # 174 tests, no network, no docker

# index any JSONL corpus, locally
RAG_QDRANT__PATH=data/qdrant_local uv run python scripts/ingest.py --data data/mycorpus

# compare architectures against a labelled set
uv run python scripts/benchmark_retrieval.py --golden eval/golden.jsonl --k 5

# generate questions from the corpus itself, no labelling needed
uv run python scripts/probe_benchmark.py --probes 300 --k 5

# public benchmarks with official human labels
uv run python scripts/beir_ingest.py --dataset data/beir/scifact
uv run python scripts/beir_benchmark.py --dataset data/beir/scifact --k 10
```

## Status of the measurements

Early results are in `results/`. They are **not yet reliable enough to publish as
findings**, for reasons documented in [docs/methodology.md](docs/methodology.md):
configurations were selected on the same questions they were then scored on, no
significance testing was run, and the corpus changed between runs.

Work in progress: multiple public BEIR datasets with official labels, held-out
evaluation, and paired confidence intervals — so results can be verified by
running them rather than taken on trust.

## Docs

- [docs/architecture.md](docs/architecture.md) — ports, adapters, request flow
- [docs/methodology.md](docs/methodology.md) — how results are produced and what
  would invalidate them
- [docs/scaling-to-1m.md](docs/scaling-to-1m.md) — cost and memory arithmetic

Branches: `learn/rebuild` has a full walkthrough and a guided rebuild.
`meridian` applies the system to one client scenario.
