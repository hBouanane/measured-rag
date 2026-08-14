# The brief

**Meridian Capital** is a $4B asset manager. Eight analysts cover US technology
equities and publish investment memos their portfolio managers trade on.

## The problem

A 10-K runs 100 to 400 pages. Covering twelve companies across three fiscal years
means roughly forty of them. So a question like *"which of our covered companies
disclose exposure to China export controls, and how has NVIDIA's language changed
since 2023?"* costs an analyst half a day of search-and-skim before a word of the
memo is written.

The filings are public and already structured — the problem is not access, it is
that nobody can read forty documents to answer one question.

## What they asked for

A question-answering system over their coverage universe that returns an answer
with citations an analyst can verify before publishing.

## The rules the system must obey

These are not preferences. Each one rules out an architecture.

1. **Never attribute one company's disclosure to another.**
   A memo stating "AMD disclosed X" when Intel disclosed it is a compliance
   incident. This is the hard part: every filer writes the same mandated language,
   so passages from different companies are near-identical.

2. **Every claim cites company, filing and section.**
   An analyst must be able to open the source and check the sentence before it
   reaches a client.

3. **Refuse rather than guess.**
   "The filings do not state this" is a correct answer. A plausible invention is
   a firable one.

4. **Respect the as-of date.**
   A question about fiscal 2024 must not be answered from the 2026 filing.

5. **Answer in under two seconds.**
   It is used while writing. A tool that breaks the analyst's flow goes unused.

6. **Queries never leave the building.**
   What a fund is researching reveals its thesis. Sending "China export exposure
   across semiconductor holdings" to a third-party embedding API leaks the firm's
   position before it is taken. Retrieval therefore runs on-premises; only the
   final answer may use an approved vendor endpoint.

## How the rules decide the architecture

| Rule | What it forces | What it rules out |
|---|---|---|
| 1 — no cross-company attribution | chunks that name their own company and period; metadata filtering | plain semantic search, which measured **0.307** here |
| 2 — verifiable citations | numbered sources, markers parsed back to chunks | free-form generation |
| 3 — refuse when unsupported | grounded prompting, refusal path | anything optimising helpfulness over accuracy |
| 4 — as-of correctness | fiscal-year metadata filter | a flat index with no time dimension |
| 5 — under two seconds | dense retrieval, no reranker | cross-encoder reranking, at **15.7 s/query** |
| 6 — queries stay local | on-device embeddings, self-hosted vector store | hosted embedding APIs |

Rules 1, 5 and 6 each independently remove a component that a default RAG design
would have included. That is the whole argument: the architecture is what remains
after the requirements have eliminated the alternatives.

## The corpus

SEC EDGAR 10-K filings, public domain, fetched at the rate the SEC permits.
Twelve companies, fiscal years 2023 to 2026 — the coverage universe stands in for
whatever a given desk follows.
